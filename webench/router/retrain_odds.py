"""How often each result of ``webench router retrain providers`` would come out, by what is true of the rivals.

Each study makes up the scores of one run, a first look and the rest of the questions, and reads them by the rule's own
words. The scores of a step are drawn as one normal sum, so a study costs the same however many questions it asks.
"""

import math
import random
from collections import Counter
from collections.abc import Sequence
from statistics import NormalDist
from typing import get_args

from webench.models import Record, Vertical
from webench.router.provider_compare import Result, RivalVerdict, Sizes, reading_of, result_of
from webench.router.provider_rule import ProviderRule
from webench.stats import PairedDiff, Z

STUDIES = 2_000
SEED = 0


class Odds(Record):
    """How often each result comes out, on made-up scores."""

    really: str  # what is true of the rivals
    candidate: float
    keep_todays: float
    not_shown: float


def _sizes(lead: float, questions: int, *, spread: float, share_using: float) -> Sizes:
    """Of a rival ``lead`` points a call ahead over ``questions``, at no added cost or time. The interval and the share
    of redraws are those a bootstrap tends to."""
    error = spread / math.sqrt(questions)
    change = PairedDiff(
        n=questions,
        mean_diff=lead,
        ci95=(lead - Z * error, lead + Z * error),
        significant=abs(lead) > Z * error,
        seed=SEED,
        resamples=0,
    )
    none_added = PairedDiff(n=questions, mean_diff=0, ci95=(0, 0), significant=False, seed=SEED, resamples=0)
    return Sizes(
        change=change,
        leads=NormalDist().cdf(lead / error),
        answer_points=share_using * lead,
        answer_cost=none_added,
        answer_time=none_added,
    )


def _shares(gains: Sequence[float], rule: ProviderRule, tool: Vertical, spread: float) -> dict[Result, float]:
    """The share of studies each result comes out in, when each rival is really its one of ``gains`` points a call
    better than today's choice."""
    bars, need, rng = rule.bars(tool), rule.lead_needed(len(gains)), random.Random(SEED)
    steps = (bars.first_look, bars.verdict - bars.first_look)
    of_one = spread / math.sqrt(2)  # ``spread`` is of the difference between two providers

    def points(gain: float) -> list[float]:
        """A provider's points in each step, summed over its questions."""
        return [rng.gauss(gain * questions, of_one * math.sqrt(questions)) for questions in steps]

    def read(ahead: float, asked: int) -> RivalVerdict:
        size = _sizes(ahead / asked, asked, spread=spread, share_using=bars.answer.share_using)
        reading = reading_of(size, rule, bars, asked=asked, need=need)
        return RivalVerdict(
            rival="", word=reading.word, why=reading.why, asked=asked, questions=asked, size=size, read_sha256=""
        )

    def rival(gain: float, today: Sequence[float]) -> RivalVerdict:
        first, rest = (its - todays for its, todays in zip(points(gain), today, strict=True))
        seen = read(first, bars.first_look)
        return read(first + rest, bars.verdict) if seen.word == "STILL IN" else seen

    def study() -> Result:
        today = points(0)
        return result_of([rival(gain, today) for gain in gains], rule, tool)

    came_out = Counter(study() for _ in range(STUDIES))
    return {result: came_out[result] / STUDIES for result in get_args(Result)}


def odds_of(rivals: int, rule: ProviderRule, tool: Vertical, spread: float) -> tuple[Odds, ...]:
    """By what is true of the ``rivals``, how often each result comes out; nothing without a rival. The same arguments
    always give the same shares."""
    if not rivals:
        return ()
    worth = rule.worth_a_test.points / rule.bars(tool).answer.share_using
    others = [0.0] * (rivals - 1)
    cases = {
        "every provider is equal": [0.0, *others],
        f"one rival is {worth:.3g} points a call better, just worth a test": [worth, *others],
        f"one rival is {2 * worth:.3g} points a call better": [2 * worth, *others],
        f"every rival is {2 * worth:.3g} points a call worse": [-2 * worth] * rivals,
    }
    shares = {really: _shares(gains, rule, tool, spread) for really, gains in cases.items()}
    return tuple(
        Odds(
            really=really, candidate=share["candidate"], keep_todays=share["keep today's"], not_shown=share["not shown"]
        )
        for really, share in shares.items()
    )
