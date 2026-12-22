"""The statistics behind `webench check`: the sign test, the chi-square tail and the Friedman test, by hand."""

import math

import pytest

from webench.check.stats import chi2_sf, friedman, sign_test_p


def test_sign_test_eight_of_ten() -> None:
    assert sign_test_p(8, 2) == pytest.approx(2 * (1 + 10 + 45) / 2**10)


def test_sign_test_is_symmetric_and_one_without_pairs() -> None:
    assert sign_test_p(2, 8) == sign_test_p(8, 2)
    assert sign_test_p(0, 0) == 1.0
    assert sign_test_p(5, 5) == 1.0


def test_sign_test_takes_more_pairs_than_a_float_power_of_two_holds() -> None:
    assert 0.0 < sign_test_p(1200, 900) < 1e-9
    assert sign_test_p(1000, 1000) == 1.0


@pytest.mark.parametrize(
    ("x", "df", "expected"),
    [
        (3.841458820694124, 1, 0.05),
        (5.991464547107979, 2, 0.05),
        (7.814727903251178, 3, 0.05),
        (9.487729036781154, 4, 0.05),
        (6.5, 2, math.exp(-3.25)),
        (0.0, 3, 1.0),
    ],
)
def test_chi2_tail_matches_the_tables(x: float, df: int, expected: float) -> None:
    assert chi2_sf(x, df) == pytest.approx(expected, rel=1e-9)


def test_chi2_tail_refuses_a_bad_df() -> None:
    with pytest.raises(ValueError, match="df"):
        chi2_sf(1.0, 0)


def test_friedman_on_a_hand_computed_table() -> None:
    table = {
        "q1": {"a": 0.9, "b": 0.6, "c": 0.1},
        "q2": {"a": 0.8, "b": 0.5, "c": 0.2},
        "q3": {"a": 0.7, "b": 0.4, "c": 0.3},
        "q4": {"a": 0.5, "b": 0.6, "c": 0.0},
    }
    result = friedman(table)
    assert result.n == 4
    assert result.providers == ["a", "b", "c"]
    assert result.mean_rank == {"a": 2.75, "b": 2.25, "c": 1.0}
    assert result.statistic == pytest.approx(6.5)
    assert result.p == pytest.approx(math.exp(-3.25))


def test_friedman_averages_tied_ranks_and_drops_incomplete_rows() -> None:
    table = {"q1": {"a": 0.5, "b": 0.5, "c": 0.0}, "q2": {"a": 1.0, "b": 0.0}}
    result = friedman(table)
    assert result.n == 1
    assert result.mean_rank == {"a": 2.5, "b": 2.5, "c": 1.0}


def test_friedman_needs_two_providers_and_a_full_row() -> None:
    with pytest.raises(ValueError, match="two providers"):
        friedman({"q1": {"a": 1.0}})
    with pytest.raises(ValueError, match="every provider"):
        friedman({"q1": {"a": 1.0, "b": 0.0}, "q2": {"a": 1.0, "c": 0.0}})


def test_friedman_corrects_for_ties() -> None:
    table = {"q1": {"a": 0.5, "b": 0.5, "c": 0.0}, "q2": {"a": 1.0, "b": 0.5, "c": 0.0}}
    assert friedman(table).statistic == pytest.approx(3.25 / (1 - 6 / (2 * 3 * 8)))


def test_friedman_is_zero_when_every_row_is_all_ties() -> None:
    result = friedman({"q1": {"a": 0.5, "b": 0.5}, "q2": {"a": 0.0, "b": 0.0}})
    assert (result.statistic, result.p) == (0.0, 1.0)
