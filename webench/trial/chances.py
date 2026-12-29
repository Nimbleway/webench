"""How likely each word is before anything is paid for, from how much two sides' answers differed before."""

import math
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from statistics import NormalDist, fmean
from types import MappingProxyType
from typing import Literal

from webench import stats
from webench.change.rule import ChangeRule
from webench.change.verdict import Word, floor_shown, measure_shown, word_of
from webench.explain.models import ExplainInput
from webench.explain.pairs import RESOURCES
from webench.models import Record
from webench.trial.experiment import Change, Experiment
from webench.trial.made_up import Gap, Gaps, much_larger, read_earlier

STUDIES = 1000
MOST_LARGE = 6  # questions whose every swap is counted: each one doubles the work
Gain = Literal["best", "half", "none"]
SHARES: Mapping[Gain, float] = MappingProxyType({"best": 1.0, "half": 0.5, "none": 0.0})
"""How much of its ``best_gain`` a change truly has."""


class WordChances(Record):
    """How often each word came out over the made-up trials, when the change truly has ``gain``."""

    change: str
    gain: Gain
    keep: float
    drop: float
    not_shown: float


class Chances(Record):
    questions: int  # in each made-up trial
    earlier_questions: int  # they were drawn from
    studies: int
    words: list[WordChances]
    false_keep: float  # how often any change is kept when none of them changes anything

    def keep_at_best(self, change: str) -> float:
        return {row.change: row.keep for row in self.words if row.gain == "best"}[change]


def _swap_p(gaps: Sequence[float]) -> float:
    """``stats.swap_p``, quickly: every swap of the few questions much larger than most, the others' by the normal
    curve."""
    seen = abs(math.fsum(gaps)) - stats.TOLERANCE
    if seen <= 0:
        return 1.0
    fewest = 2.0 ** (1 - len(gaps))  # of so few questions' swaps, one and its mirror image are always as far from 0
    sizes = sorted((abs(gap) for gap in gaps if gap), reverse=True)
    bar = much_larger(sizes)
    large = [size for size in sizes[:MOST_LARGE] if size > bar]
    others = sizes[len(large) :]
    sums = [0.0]
    for size in large:
        sums = [one + swapped for one in sums for swapped in (size, -size)]
    width = math.sqrt(2 * math.sumprod(others, others))
    return max(fewest, fmean(math.erfc((seen - one) / width) for one in sums))


def _redrawn_below(gaps: Sequence[float], value: float) -> float:
    """``stats.redrawn_below`` by the normal curve, for the mean of ``gaps``."""
    mean = math.fsum(gaps) / len(gaps)
    error = math.dist(gaps, [mean] * len(gaps)) / len(gaps)
    return NormalDist(mean, error).cdf(value) if error else float(mean < value)


def _with_gain(asked: Gaps, change: Change, share: float, rule: ChangeRule, *, pairs: int) -> Gaps:
    """The gaps, each summed over a question's ``pairs`` pairs, when the change truly has ``share`` of its best gain."""
    gained = dict(asked)
    for name, best in change.best_gain.items():
        gain = share * best
        of_ratios = pairs * math.log1p(gain) if rule.on_typical(name) else None
        gained[name] = [
            Gap(
                tested=one.tested + (gain * one.unit if of_ratios is None else of_ratios),
                total=one.total + gain * one.unit,
                unit=one.unit,
            )
            for one in asked[name]
        ]
    return gained


def _words(changes: Sequence[Gaps], rule: ChangeRule, *, pairs: int) -> list[Word]:
    """Each change's word, from its gaps by measure, each summed over a question's ``pairs`` pairs."""
    tested = [{name: [one.tested for one in of_measure] for name, of_measure in gaps.items()} for gaps in changes]
    by_chance = [_swap_p(gaps[name]) for gaps in tested for name in rule.measures]
    ps = iter(stats.corrected(by_chance, rule.correction))
    words = []
    for gaps, change in zip(tested, changes, strict=True):
        measures = [
            measure_shown(
                next(ps),
                math.fsum(gaps[name]),
                rule,
                total=math.fsum(one.total for one in change[name]),
                higher_is_better=name not in RESOURCES,
            )
            for name in rule.measures
        ]
        floors = [
            floor_shown(
                name,
                rule,
                below=_redrawn_below(gaps[name], floor * pairs),
                didnt_fall=1 - _redrawn_below(gaps[name], 0.0),
            )
            for name, floor in rule.floors.items()
        ]
        words.append(word_of(measures, floors))
    return words


def chances(
    earlier: ExplainInput, experiment: Experiment, rule: ChangeRule, *, questions: int, studies: int = STUDIES
) -> Chances:
    """The words that made-up trials of ``questions`` questions get by ``rule``. Each trial draws whole questions from
    the ``earlier`` answers of two sides, whose differences are first centred so that neither side is better; then each
    change's ``best_gain``, half of it, or nothing is added. NoVerdict when the earlier answers have no two sides."""
    read, rng = read_earlier(earlier, experiment, rule), random.Random(experiment.seed)
    pairs = len(experiment.models) * experiment.repeats
    counts: Counter[tuple[str, Gain, Word]] = Counter()
    false_keeps = 0
    for study in range(studies):
        swapped = study % 2 == 1
        asked = [read.drawn(questions=questions, pairs=pairs, swapped=swapped, rng=rng) for _ in experiment.changes]
        for gain, share in SHARES.items():
            with_gain = [
                _with_gain(one, change, share, rule, pairs=pairs)
                for one, change in zip(asked, experiment.changes, strict=True)
            ]
            words = _words(with_gain, rule, pairs=pairs)
            counts.update((change.name, gain, word) for change, word in zip(experiment.changes, words, strict=True))
            false_keeps += gain == "none" and "KEEP" in words
    return Chances(
        questions=questions,
        earlier_questions=len(read.questions),
        studies=studies,
        words=[
            WordChances(
                change=change.name,
                gain=gain,
                keep=counts[change.name, gain, "KEEP"] / studies,
                drop=counts[change.name, gain, "DROP"] / studies,
                not_shown=counts[change.name, gain, "NOT SHOWN"] / studies,
            )
            for change in experiment.changes
            for gain in SHARES
        ],
        false_keep=false_keeps / studies,
    )
