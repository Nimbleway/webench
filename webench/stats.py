"""The statistics behind every number.

``estimate``, ``wilson`` and ``nearest_rank`` are exactly the formulas behind webench.net's charts.
``paired_bootstrap`` compares two vendor configs on the prompts both have; ``judge_noise`` measures the judge against
itself from a repeat pass.
"""

import math
import random
import statistics
from collections.abc import Mapping, Sequence

from webench.models import Record

Z = 1.96
TOLERANCE = 1e-9
"""Float sums drift: a value at a threshold counts as on it (a call that fills a budget exactly still fits)."""


class Interval(Record):
    """A mean with its 95% interval, each rounded to 4 decimals."""

    mean: float
    low: float
    high: float


class PairedDiff(Record):
    """The mean of ``n`` differences a - b, with a seeded percentile-bootstrap 95% interval that draws whole prompts.
    ``significant``: the interval is off 0 by more than float noise. One shared prompt never is: every resample of it
    is that prompt, so its interval is a point."""

    n: int
    mean_diff: float
    ci95: tuple[float, float]
    significant: bool
    seed: int
    resamples: int
    questions: int | None = None  # the keys drawn, where ``n`` counts every one's differences; None: not recorded


class RatioInterval(Record):
    """A sum over a sum, over ``n`` keys, with a seeded percentile-bootstrap 95% interval."""

    n: int
    ratio: float
    ci95: tuple[float, float]


def estimate(values: Sequence[float]) -> Interval:
    """Mean with a normal-approximation 95% interval, clipped to 0-1."""
    if not values:
        raise ValueError("estimate needs at least one value")
    mean = statistics.mean(values)
    half = Z * statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return Interval(mean=round(mean, 4), low=round(max(0.0, mean - half), 4), high=round(min(1.0, mean + half), 4))


def wilson(successes: int, n: int) -> Interval:
    """A share with its Wilson 95% interval, clipped to 0-1."""
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError(f"wilson needs 0 <= successes <= n and n > 0, got {successes}/{n}")
    p = successes / n
    centre = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return Interval(mean=round(p, 4), low=round(max(0.0, centre - half), 4), high=round(min(1.0, centre + half), 4))


def nearest_rank(sorted_values: Sequence[float], q: float) -> float:
    """The value at quantile ``q`` of already-sorted values: ``sorted_values[round(q * (len - 1))]``."""
    if not sorted_values:
        raise ValueError("nearest_rank needs at least one value")
    return sorted_values[round(q * (len(sorted_values) - 1))]


def paired_bootstrap(
    a: Mapping[str, float], b: Mapping[str, float], *, seed: int = 0, resamples: int = 2000
) -> PairedDiff:
    """Mean of a - b over the keys both have, with a seeded bootstrap interval. ValueError if none are shared."""
    shared = a.keys() & b.keys()
    if not shared:
        raise ValueError("paired_bootstrap needs at least one key both sides have")
    return grouped_bootstrap({key: [a[key] - b[key]] for key in shared}, seed=seed, resamples=resamples)


def grouped_bootstrap(diffs: Mapping[str, Sequence[float]], *, seed: int = 0, resamples: int = 2000) -> PairedDiff:
    """The mean of every key's differences, each counting once, with an interval that resamples whole keys: a key's
    differences (a question's, one per model) are drawn together. ValueError if there are none."""
    found = ratio_bootstrap(
        {key: (math.fsum(values), len(values)) for key, values in diffs.items()}, seed=seed, resamples=resamples
    )
    return PairedDiff(
        n=sum(len(values) for values in diffs.values()),
        mean_diff=found.ratio,
        ci95=found.ci95,
        significant=found.n > 1 and (found.ci95[0] > TOLERANCE or found.ci95[1] < -TOLERANCE),
        seed=seed,
        resamples=resamples,
        questions=found.n,
    )


def ratio_bootstrap(parts: Mapping[str, tuple[float, float]], *, seed: int = 0, resamples: int = 2000) -> RatioInterval:
    """The parts' first numbers summed, over their second numbers summed, with an interval that resamples whole keys:
    what one key holds (a question's answers from every agent) is drawn together. Second numbers can't be negative, or
    all 0. A resample whose second numbers are all 0 has no ratio and is left out."""
    if not parts:
        raise ValueError("ratio_bootstrap needs at least one key")
    if resamples < 1:
        raise ValueError(f"resamples must be at least 1, got {resamples}")
    drawn = [parts[key] for key in sorted(parts)]  # sorted, so the result doesn't depend on dict order

    def ratio(chosen: Sequence[tuple[float, float]]) -> float:
        return math.fsum(top for top, _ in chosen) / math.fsum(bottom for _, bottom in chosen)

    rng = random.Random(seed)
    draws = (rng.choices(drawn, k=len(drawn)) for _ in range(resamples))
    ratios = sorted(ratio(chosen) for chosen in draws if any(bottom for _, bottom in chosen))
    ci95 = (ratios[int(0.025 * len(ratios))], ratios[max(0, int(0.975 * len(ratios)) - 1)])
    return RatioInterval(n=len(drawn), ratio=ratio(drawn), ci95=ci95)


class JudgeNoise(Record):
    """How much one answer's score moves between two independent judge passes, over the answers both scored.
    ``sd`` is one pass's per-answer SD: the SD of the differences (n - 1) over sqrt(2), since a difference of two
    passes carries the noise twice; None below two answers. ``mean_abs_diff`` is the mean |first - second|."""

    n: int
    sd: float | None
    mean_abs_diff: float


def judge_noise(first: Mapping[str, float], second: Mapping[str, float]) -> JudgeNoise:
    """The judge's noise from two passes keyed alike. ValueError if no key has both."""
    shared = sorted(first.keys() & second.keys())
    if not shared:
        raise ValueError("judge_noise needs at least one answer both passes scored")
    diffs = [first[key] - second[key] for key in shared]
    return JudgeNoise(
        n=len(diffs),
        sd=statistics.stdev(diffs) / math.sqrt(2) if len(diffs) > 1 else None,
        mean_abs_diff=statistics.fmean(abs(diff) for diff in diffs),
    )
