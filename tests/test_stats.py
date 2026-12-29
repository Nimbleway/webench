"""Statistics. The reference formulas are the ones behind webench.net's charts."""

import math
import statistics

import pytest

from webench.stats import clustered_bootstrap, estimate, nearest_rank, paired_bootstrap, ratio_bootstrap, wilson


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


def test_clustered_bootstrap_is_the_paired_one_with_one_difference_per_prompt_and_draws_whole_prompts() -> None:
    diffs = {"q1": 0.3, "q2": -0.1, "q3": 0.25, "q4": 0.05}
    single = clustered_bootstrap({key: [diff] for key, diff in diffs.items()}, seed=7)
    plain = paired_bootstrap(diffs, dict.fromkeys(diffs, 0.0), seed=7)
    assert single.n == 4
    assert single.mean_diff == pytest.approx(plain.mean_diff)
    assert single.ci95 == pytest.approx(plain.ci95)
    copied = clustered_bootstrap({key: [diff] * 5 for key, diff in diffs.items()}, seed=7)
    assert copied.n == 20 and copied.ci95 == pytest.approx(plain.ci95), "copies of a prompt's answers add no evidence"
    assert not clustered_bootstrap({"q1": [0.2, 0.3]}).significant
    with pytest.raises(ValueError):
        clustered_bootstrap({"q1": []})


def test_one_shared_prompt_is_never_significant() -> None:
    only = paired_bootstrap({"q1": 0.9}, {"q1": 0.8})
    assert only.n == 1 and only.ci95 == pytest.approx((0.1, 0.1))
    assert not only.significant


def test_ratio_bootstrap_of_differences_over_ones_is_the_paired_bootstrap() -> None:
    a = {f"p{i}": value for i, value in enumerate([0.9, 0.4, 0.7, 0.2, 0.8, 0.5])}
    b = {f"p{i}": value for i, value in enumerate([0.5, 0.5, 0.6, 0.1, 0.9, 0.3])}

    paired = paired_bootstrap(a, b, resamples=1000)
    ratio = ratio_bootstrap({k: (a[k] - b[k], 1.0) for k in a}, resamples=1000)

    assert (ratio.n, ratio.ratio, *ratio.ci95) == pytest.approx((paired.n, paired.mean_diff, *paired.ci95))


def test_ratio_bootstrap_divides_the_sums() -> None:
    found = ratio_bootstrap({"a": (1.0, 2.0), "b": (9.0, 10.0), "c": (1.0, 3.0), "d": (2.0, 5.0)})

    assert found.ratio == pytest.approx(13 / 20)
    assert found.ci95[0] < found.ratio < found.ci95[1]


@pytest.mark.parametrize(("parts", "resamples"), [({}, 10), ({"a": (1.0, 1.0)}, 0)])
def test_ratio_bootstrap_refuses_nothing_to_draw_from(parts: dict[str, tuple[float, float]], resamples: int) -> None:
    with pytest.raises(ValueError, match="at least"):
        ratio_bootstrap(parts, resamples=resamples)
