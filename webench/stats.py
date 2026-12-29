"""The statistics behind every number.

``estimate``, ``wilson`` and ``nearest_rank`` are exactly the formulas behind webench.net's charts.
``paired_bootstrap`` compares two vendor configs on the prompts both have; ``judge_noise`` measures the judge against
itself from a repeat pass.
"""

import bisect
import math
import random
import statistics
from collections.abc import Mapping, Sequence
from typing import Literal

from webench.models import Record

Z = 1.96
Correction = Literal["holm", "bonferroni"]
"""How several tests share one chance of a false find: ``bonferroni`` gives each the same part of it, ``holm`` the
smallest p the smallest part and each next one more."""
TOLERANCE = 1e-9
"""Float sums drift: a value at a threshold counts as on it (a call that fills a budget exactly still fits)."""


class Interval(Record):
    """A mean with its 95% interval, each rounded to 4 decimals."""

    mean: float
    low: float
    high: float


class PairedDiff(Record):
    """The mean of ``n`` differences a - b, with a seeded percentile-bootstrap 95% interval that draws whole prompts.
    One shared prompt is never ``significant``: every resample of it is that prompt, so its interval is a point."""

    n: int
    mean_diff: float
    ci95: tuple[float, float]
    significant: bool
    seed: int
    resamples: int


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
        significant=found.n > 1 and (found.ci95[0] > 0 or found.ci95[1] < 0),
        seed=seed,
        resamples=resamples,
    )


def _totals(groups: Mapping[str, Sequence[float]]) -> list[tuple[float, int]]:
    """Each group's sum and size, sorted by key: no result depends on dict order. ValueError if there are none."""
    if not (kept := [groups[key] for key in sorted(groups) if groups[key]]):
        raise ValueError("needs at least one difference")
    return [(math.fsum(diffs), len(diffs)) for diffs in kept]


def _redrawn_means(totals: Sequence[tuple[float, int]], seed: int, resamples: int) -> list[float]:
    """The mean difference of each redraw of whole groups, sorted."""
    if resamples < 1:
        raise ValueError(f"resamples must be at least 1, got {resamples}")
    rng = random.Random(seed)
    draws = (rng.choices(totals, k=len(totals)) for _ in range(resamples))
    return sorted(math.fsum(total for total, _ in draw) / sum(size for _, size in draw) for draw in draws)


def clustered_bootstrap(groups: Mapping[str, Sequence[float]], *, seed: int = 0, resamples: int = 2000) -> PairedDiff:
    """The mean of paired differences grouped by prompt, with a seeded bootstrap interval that draws whole groups: a
    prompt several models answered is one draw, not several. With one difference per prompt it is
    ``paired_bootstrap``. ``n`` counts the differences. ValueError if there are none."""
    totals = _totals(groups)
    means = _redrawn_means(totals, seed, resamples)
    ci95 = (means[int(0.025 * resamples)], means[max(0, int(0.975 * resamples) - 1)])
    n = sum(size for _, size in totals)
    return PairedDiff(
        n=n,
        mean_diff=math.fsum(total for total, _ in totals) / n,
        ci95=ci95,
        significant=len(totals) > 1 and (ci95[0] > 0 or ci95[1] < 0),
        seed=seed,
        resamples=resamples,
    )


def redrawn_below(groups: Mapping[str, Sequence[float]], value: float, *, seed: int, resamples: int) -> float:
    """The share of redraws of whole groups whose mean difference is below ``value``: the one-sided chance that
    ``clustered_bootstrap``'s interval would be read at."""
    return bisect.bisect_left(_redrawn_means(_totals(groups), seed, resamples), value) / resamples


def swap_p(groups: Mapping[str, Sequence[float]], *, seed: int, swaps: int) -> float:
    """How often the summed difference is at least as far from 0 when the two sides of whole groups are swapped at
    random. The ratio of the sides' totals gives the same p: with their sum fixed, it moves with the difference."""
    gaps = [total for total, _ in _totals(groups)]
    seen = abs(math.fsum(gaps)) - TOLERANCE
    rng = random.Random(seed)
    far = sum(abs(math.sumprod(rng.choices((1.0, -1.0), k=len(gaps)), gaps)) >= seen for _ in range(swaps))
    return (far + 1) / (swaps + 1)


def corrected(ps: Sequence[float], correction: Correction) -> list[float]:
    """Each p for being one of several, in the order given: below alpha exactly when ``correction`` lets it pass."""
    if correction == "bonferroni":
        return [min(1.0, p * len(ps)) for p in ps]
    passed = [0.0] * len(ps)
    highest = 0.0  # a p can't pass where a smaller one failed
    for rank, position in enumerate(sorted(range(len(ps)), key=ps.__getitem__)):
        highest = max(highest, min(1.0, ps[position] * (len(ps) - rank)))
        passed[position] = highest
    return passed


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
