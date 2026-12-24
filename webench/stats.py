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
    """The mean of a - b over shared prompts, with a seeded percentile-bootstrap 95% interval. One shared prompt is
    never ``significant``: every resample of one diff is that diff, so its interval is a point."""

    n: int
    mean_diff: float
    ci95: tuple[float, float]
    significant: bool
    seed: int
    resamples: int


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
    shared = sorted(a.keys() & b.keys())  # sorted, so the result doesn't depend on dict order
    if not shared:
        raise ValueError("paired_bootstrap needs at least one key both sides have")
    if resamples < 1:
        raise ValueError(f"resamples must be at least 1, got {resamples}")
    diffs = [a[k] - b[k] for k in shared]
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(resamples))
    ci95 = (means[int(0.025 * resamples)], means[max(0, int(0.975 * resamples) - 1)])
    return PairedDiff(
        n=len(diffs),
        mean_diff=statistics.fmean(diffs),
        ci95=ci95,
        significant=len(diffs) > 1 and (ci95[0] > 0 or ci95[1] < 0),
        seed=seed,
        resamples=resamples,
    )


def clustered_bootstrap(groups: Mapping[str, Sequence[float]], *, seed: int = 0, resamples: int = 2000) -> PairedDiff:
    """The mean of paired differences grouped by prompt, with a seeded bootstrap interval that draws whole groups: a
    prompt several models answered is one draw, not several. With one difference per prompt it is
    ``paired_bootstrap``. ``n`` counts the differences. ValueError if there are none."""
    kept = [groups[key] for key in sorted(groups) if groups[key]]
    if not kept:
        raise ValueError("clustered_bootstrap needs at least one difference")
    totals = [(math.fsum(diffs), len(diffs)) for diffs in kept]
    rng = random.Random(seed)
    draws = (rng.choices(totals, k=len(totals)) for _ in range(resamples))
    means = sorted(math.fsum(total for total, _ in draw) / sum(size for _, size in draw) for draw in draws)
    ci95 = (means[int(0.025 * resamples)], means[max(0, int(0.975 * resamples) - 1)])
    n = sum(size for _, size in totals)
    return PairedDiff(
        n=n,
        mean_diff=math.fsum(total for total, _ in totals) / n,
        ci95=ci95,
        significant=len(kept) > 1 and (ci95[0] > 0 or ci95[1] < 0),
        seed=seed,
        resamples=resamples,
    )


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
