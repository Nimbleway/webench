"""The verdict on a change: today's arm and the changed one on the same questions, by a rule written before. Answers to
one question stay together in every test, whoever gave them and however often it was asked."""

import math
import statistics
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from typing import Literal

from webench import stats
from webench.change.rule import ChangeRule
from webench.errors import InvalidChangeRule, NoVerdict
from webench.explain.models import Contrast, ExplainAnswer, ExplainCall, ExplainInput, ExplainManifest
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
FloorShown = Literal["holds", "worse", "not shown"]
NEAR = 0.2  # a chance within a fifth of its bar is called close: chance alone could have put it on the other side
COSTS = frozenset({"total_cost_usd", "web_cost_usd", "model_cost_usd"})
WEB_COSTS = COSTS - {"model_cost_usd"}
Gaps = Mapping[str, Sequence[float]]
"""How far every pair of answers is apart, by question: later - reference, or the logarithm of their ratio."""


class MeasureVerdict(Record):
    """One measure of the rule, over all pairs."""

    measure: str
    label: str
    reference_mean: float
    later_mean: float
    reference_median: float  # decides nothing
    later_median: float
    reference_highest: float
    later_highest: float  # one very slow or dear answer on this side alone makes a false "better" or "worse" likelier
    change: PairedDiff
    typical: PairedDiff | None = None  # the typical answer's change as a share, when the rule tests that
    total_rose: bool = False  # the typical answer is surely better and the total rose: so nothing is shown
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

    @property
    def shown(self) -> FloorShown:
        return "holds" if self.holds else "worse" if self.worse else "not shown"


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


def _refuse_unknown(kind: str, named: Collection[str], known: Collection[str]) -> None:
    if unknown := sorted(set(named) - set(known)):
        raise InvalidChangeRule(f"{kind}: the answers have no {', '.join(unknown)}; they have {', '.join(known)}")


def _compared(given: ExplainInput, rule: ChangeRule) -> list[Contrast]:
    contrasts = {contrast.name: contrast for contrast in given.manifest.contrasts}
    _refuse_unknown("contrasts", rule.contrasts, contrasts)
    return [contrasts[name] for name in rule.contrasts or contrasts]


def named_measures(
    manifest: ExplainManifest, *, measures: Collection[str], floors: Collection[str]
) -> dict[str, Measure]:
    """How an answer counts on each of ``measures`` and ``floors``. InvalidChangeRule for one the answers don't have."""
    metrics = metric_measures(manifest)
    every = {**metrics, **RESOURCES}
    _refuse_unknown("measures", measures, every)
    _refuse_unknown("floors", floors, metrics)
    return {name: every[name] for name in (*measures, *floors)}


def only_condition(answers: Sequence[ExplainAnswer]) -> str:
    """NoVerdict when there are no answers, or they were given under several conditions."""
    if not (asked := conditions(answers)):
        raise NoVerdict("there are no answers")
    if len(asked) > 1:
        raise NoVerdict(f"the answers were given under several conditions ({', '.join(asked)}): give one at a time")
    return asked[0]


def is_unpriced(call: ExplainCall) -> bool:
    """A call that may have cost something nobody knows. A model's own searches are in its price."""
    if call.status == "refused" or call.tool == BUILT_IN_SEARCH:
        return False
    return call.cost_usd is None or not math.isfinite(call.cost_usd) or call.zero_cost == "unknown"


def lacks(answer: ExplainAnswer, name: str, measure: Measure) -> bool:
    """Whether what the answer counts on ``measure``, called ``name``, isn't known."""
    if (value := measure(answer)) is not None and not math.isfinite(value):
        return True
    if name not in RESOURCES:
        return answer.status == "ok" and name in answer.scores and answer.scores[name] is None
    # an answer that failed without a trace of what it did and spent
    left_nothing = answer.status != "ok" and not answer.calls and RESOURCES["total_cost_usd"](answer) == 0
    return (
        value is None or (name in COSTS and left_nothing) or (name in WEB_COSTS and any(map(is_unpriced, answer.calls)))
    )


def has_no_ratio(answer: ExplainAnswer, name: str, measure: Measure, rule: ChangeRule) -> bool:
    """Whether ``rule`` decides the measure called ``name`` on ratios and the answer took or cost nothing."""
    return rule.on_typical(name) and (value := measure(answer)) is not None and value <= 0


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
    answers = [answer for pair in pairs for answer in (pair.later, pair.reference)]
    for name, measure in measures.items():
        lacking = Counter(answer.arm for answer in answers if lacks(answer, name, measure))
        nothing = Counter(
            answer.arm
            for answer in answers
            if has_no_ratio(answer, name, measure, rule) and not lacks(answer, name, measure)
        )
        one_sided = sum((measure(pair.later) is None) != (measure(pair.reference) is None) for pair in pairs)
        if nothing:
            found.append(
                f"answers with a {name} of 0 or less, which has no ratio: {_listed(nothing)} (a rule with "
                'time_and_cost = "total" can decide on them)'
            )
        if lacking:
            found.append(f"answers without a known {name}: {_listed(lacking)}")
        elif one_sided:
            found.append(f"pairs with {name} on one side only: {one_sided}")
        elif (n := len(measured_gaps(pairs, measure))) < rule.min_questions:
            found.append(f"{n} questions with {name}, and the rule needs {rule.min_questions}")
    return found


def measured_gaps(pairs: Sequence[Pair], measure: Measure) -> dict[str, list[float]]:
    """Later - reference by question, over the pairs that have the measure on both sides."""
    gaps: dict[str, list[float]] = {}
    for pair in pairs:
        later, reference = measure(pair.later), measure(pair.reference)
        if later is not None and reference is not None:
            gaps.setdefault(pair.question_id, []).append(later - reference)
    return gaps


def tested_gaps(name: str, pairs: Sequence[Pair], measure: Measure, rule: ChangeRule) -> dict[str, list[float]]:
    """What ``rule`` tests the measure called ``name`` on, by question: later - reference, or ln(later / reference) for
    a time or cost that the typical answer decides. A pair with a time or cost of 0 has no ratio: it is left out."""
    if not rule.on_typical(name):
        return measured_gaps(pairs, measure)

    def logarithm(answer: ExplainAnswer) -> float | None:
        value = measure(answer)
        return math.log(value) if value is not None and value > 0 else None

    return measured_gaps(pairs, logarithm)


def _is_close(chance: float, bar: float) -> bool:
    return (1 - NEAR) * bar <= chance <= bar / (1 - NEAR)


def floor_shown(metric: str, rule: ChangeRule, *, below: float, didnt_fall: float) -> FloorShown:
    """Whether the floor of ``metric`` holds, by the chance that it lost more (``below``) and that it didn't fall."""
    if below <= rule.floor_chance:
        return "holds"
    return "worse" if metric not in rule.measures and didnt_fall <= rule.floor_chance else "not shown"


def _floor(metric: str, label: str, gaps: Gaps, rule: ChangeRule, seed: int) -> FloorVerdict:
    floor = rule.floors[metric]
    below = stats.redrawn_below(gaps, floor, seed=seed, resamples=rule.resamples)
    didnt_fall = 1 - stats.redrawn_below(gaps, 0.0, seed=seed, resamples=rule.resamples)
    shown = floor_shown(metric, rule, below=below, didnt_fall=didnt_fall)
    may_drop = shown != "holds" and metric not in rule.measures
    return FloorVerdict(
        metric=metric,
        label=label,
        floor=floor,
        change=statistics.fmean(gap for of_question in gaps.values() for gap in of_question),
        chance_below=below,
        holds=shown == "holds",
        worse=shown == "worse",
        close=_is_close(below, rule.floor_chance) or (may_drop and _is_close(didnt_fall, rule.floor_chance)),
    )


def word_of(measures: Collection[Shown], floors: Collection[FloorShown]) -> Word:
    """Better in one and surely worse in another is a DROP too: whoever accepts such a trade leaves that measure out
    of the rule before the run."""
    if "worse" in measures or "worse" in floors:
        return "DROP"
    if "better" in measures and all(floor == "holds" for floor in floors):
        return "KEEP"
    return "NOT SHOWN"


def measure_shown(p: float, change: float, rule: ChangeRule, *, total: float, higher_is_better: bool) -> Shown:
    """What a corrected chance ``p`` says of a measure whose tested differences add up to, or average, ``change``. A
    time or cost isn't better when its ``total``, later - reference, rose."""
    if p >= rule.alpha:
        return "not shown"
    if (change > 0) != higher_is_better:
        return "worse"
    return "better" if higher_is_better or total <= stats.TOLERANCE else "not shown"


def _typical_change(ratios: Gaps, *, seed: int, resamples: int) -> PairedDiff:
    """The mean of ``ratios``, which are logarithms, as a share: -0.2 is 20% less."""
    logarithms = stats.clustered_bootstrap(ratios, seed=seed, resamples=resamples)
    low, high = logarithms.ci95
    return logarithms.model_copy(
        update={"mean_diff": math.expm1(logarithms.mean_diff), "ci95": (math.expm1(low), math.expm1(high))}
    )


def _measured(
    name: str, measured: Measured, pairs: Sequence[Pair], measure: Measure, p: float, rule: ChangeRule, seed: int
) -> MeasureVerdict:
    later = [value for pair in pairs if (value := measure(pair.later)) is not None]
    reference = [value for pair in pairs if (value := measure(pair.reference)) is not None]
    change = stats.clustered_bootstrap(measured_gaps(pairs, measure), seed=seed, resamples=rule.resamples)
    typical = None
    if rule.on_typical(name):
        typical = _typical_change(tested_gaps(name, pairs, measure, rule), seed=seed, resamples=rule.resamples)
    shown = measure_shown(
        p,
        (typical or change).mean_diff,
        rule,
        total=math.fsum(later) - math.fsum(reference),
        higher_is_better=measured.higher_is_better,
    )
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
        typical=typical,
        total_rose=p < rule.alpha and shown == "not shown",
        p=p,
        shown=shown,
        close=_is_close(p, rule.alpha),
    )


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
    measures = named_measures(given.manifest, measures=rule.measures, floors=rule.floors)
    condition = only_condition(given.answers)
    pairs = {one.name: paired(given.answers, one.later, one.reference, condition) for one in contrasts}
    unfit = [f"{one.name}: {why}" for one in contrasts for why in _unfit(one, pairs[one.name], given, rule, measures)]
    if unfit:
        raise NoVerdict("; ".join(unfit))
    for one in contrasts:
        _check_floors(rule, pairs[one.name], measures)
    tests = [(one.name, name) for one in contrasts for name in rule.measures]
    if (too_few := rule.too_few_swaps(len(tests))) is not None:
        raise InvalidChangeRule(too_few)
    by_chance = [
        stats.swap_p(tested_gaps(name, pairs[one], measures[name], rule), seed=seed, swaps=rule.swaps)
        for one, name in tests
    ]
    ps = dict(zip(tests, stats.corrected(by_chance, rule.correction), strict=True))
    verdicts = []
    for one in contrasts:
        compared = pairs[one.name]
        tested = [
            _measured(name, known[name], compared, measures[name], ps[one.name, name], rule, seed)
            for name in rule.measures
        ]
        floors = [
            _floor(name, known[name].label, measured_gaps(compared, measures[name]), rule, seed) for name in rule.floors
        ]
        sides = {one.later: [pair.later for pair in compared], one.reference: [pair.reference for pair in compared]}
        verdicts.append(
            ContrastVerdict(
                contrast=one.name,
                word=word_of([one.shown for one in tested], [floor.shown for floor in floors]),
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
