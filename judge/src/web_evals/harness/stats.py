"""The statistics a summary is made of: means, standard deviations, 95% bootstrap intervals (seeded, so the same
values give the same interval), percentiles and sums of what may be unknown."""

from __future__ import annotations

import random
import statistics
from collections.abc import Iterable, Sequence

from web_evals.harness.summary_models import Interval, Metric, Percentile


def mean(values: Sequence[float]) -> float | None:
    return round(sum(values) / len(values), 2) if values else None


BOOTSTRAP_RESAMPLES = 2_000

BOOTSTRAP_SEED = 0


def sd(values: Sequence[float]) -> float | None:
    return round(statistics.stdev(values), 2) if len(values) > 1 else None


def bootstrap_ci95(values: Sequence[float]) -> Interval | None:
    """The 95% percentile-bootstrap interval of the mean of ``values``: resampled ``BOOTSTRAP_RESAMPLES`` times with
    a fixed seed, so the same values give the same interval. None below two values."""
    n = len(values)
    if n < 2:
        return None
    draw = random.Random(BOOTSTRAP_SEED).choices
    means = sorted(sum(draw(values, k=n)) / n for _ in range(BOOTSTRAP_RESAMPLES))
    return Interval(
        low=round(means[int(0.025 * BOOTSTRAP_RESAMPLES)], 2),
        high=round(means[int(0.975 * BOOTSTRAP_RESAMPLES) - 1], 2),
    )


def metric(values: Sequence[float]) -> Metric:
    return Metric(mean=mean(values), sd=sd(values), ci95=bootstrap_ci95(values), answers=len(values))


def sum_known(values: Iterable[float | None]) -> float | None:
    """The sum, or None if any part is unknown."""
    total = 0.0
    for value in values:
        if value is None:
            return None
        total += value
    return round(total, 6)


def percentile(times: Sequence[tuple[float, bool]], q: float) -> Percentile | None:
    """The ``q`` percentile (nearest rank) of ``(seconds, cut_short)`` times."""
    if not times:
        return None
    ordered = sorted(times)
    rank = max(1, -(-len(ordered) * q // 100))  # ceil(n * q / 100)
    value = ordered[int(rank) - 1][0]
    return Percentile(seconds=round(value, 1), at_least=any(cut for t, cut in ordered if t <= value))
