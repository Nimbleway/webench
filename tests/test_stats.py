"""Statistics. The reference formulas are the ones behind webench.net's charts."""

import math
import random
import statistics

import pytest

from webench.stats import bootstrap_range, estimate, nearest_rank, paired_bootstrap, wilson


def reference_estimate(values: list[float]) -> tuple[float, float, float]:
    mean = statistics.mean(values)
    half = 1.96 * statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return round(mean, 4), round(max(0.0, mean - half), 4), round(min(1.0, mean + half), 4)


def reference_wilson(successes: int, n: int) -> tuple[float, float, float]:
    p, z = successes / n, 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(p, 4), round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)


@pytest.mark.parametrize("values", [[0.2, 0.4, 0.9, 1.0, 0.55], [0.5], [0.0, 1.0], [0.81] * 7])
def test_stats_match_reference_estimate(values: list[float]) -> None:
    got = estimate(values)
    assert (got.mean, got.low, got.high) == reference_estimate(values)


@pytest.mark.parametrize(("s", "n"), [(9, 10), (0, 5), (5, 5), (37, 83)])
def test_stats_match_reference_wilson(s: int, n: int) -> None:
    got = wilson(s, n)
    assert (got.mean, got.low, got.high) == reference_wilson(s, n)


def test_stats_match_reference_nearest_rank() -> None:
    values = [float(v) for v in range(1, 21)]
    assert nearest_rank(values, 0.95) == values[round(0.95 * 19)] == 19.0
    assert nearest_rank([3.0], 0.95) == 3.0


def test_paired_bootstrap_seeded_and_paired() -> None:
    a = {"q1": 0.9, "q2": 0.8, "q3": 0.7, "q4": 0.95}
    b = {"q1": 0.6, "q2": 0.5, "q3": 0.6, "q4": 0.7, "q9": 0.0}
    first = paired_bootstrap(a, b, seed=7)
    assert first == paired_bootstrap(dict(reversed(a.items())), b, seed=7)
    assert (first.n, first.seed, first.resamples) == (4, 7, 2000)
    assert first.mean_diff == pytest.approx(0.2375)
    assert 0 < first.ci95[0] <= first.mean_diff <= first.ci95[1] and first.significant
    with pytest.raises(ValueError):
        paired_bootstrap({"q1": 1.0}, {"q2": 1.0})


def test_one_shared_prompt_is_never_significant() -> None:
    only = paired_bootstrap({"q1": 0.9}, {"q1": 0.8})
    assert only.n == 1 and only.ci95 == pytest.approx((0.1, 0.1))
    assert not only.significant


def test_two_equal_sides_measured_on_the_same_questions_are_rarely_called_different() -> None:
    """2.5% is promised at each end. Twenty questions make a percentile bootstrap somewhat narrow, hence 5%; drawing
    the two sides of a question apart gives about 10%."""
    rng, false_alarms, tests = random.Random(0), 0, 1000
    for seed in range(tests):
        moves = [rng.gauss(0, 10) for _ in range(20)]
        low, _ = bootstrap_range(
            [(move, -move) for move in moves],
            lambda drawn: statistics.fmean(a for a, _ in drawn) - statistics.fmean(b for _, b in drawn),
            tail=0.025,
            seed=seed,
            resamples=200,
        )
        false_alarms += low > 0
    assert false_alarms / tests < 0.05
