"""Router metrics on hand-computed tables: confusion, precision, recall, macro F1, ordinal scores, bootstrap."""

from collections.abc import Sequence

import pytest
from sklearn.metrics import cohen_kappa_score

from webench.router.metrics import (
    ORDER,
    bootstrap_interval,
    confusion,
    macro_f1,
    ordinal_cost,
    ordinal_scores,
    quadratic_kappa,
    score,
)

LABELS = ("search", "extract", "research", "browse")
TRUTH = ["search"] * 3 + ["extract"] * 2 + ["research"] * 3 + ["browse"] * 2
PREDICTED = ["search", "search", "research", "extract", "search", "research", "research", "search", "browse", "extract"]


def test_confusion_counts_rows_by_truth_and_columns_by_prediction() -> None:
    table = confusion(TRUTH, PREDICTED, LABELS)
    assert table.labels == LABELS
    assert table.rows_true_cols_pred == ((2, 0, 1, 0), (1, 1, 0, 0), (1, 0, 2, 0), (0, 1, 0, 1))


def test_precision_recall_and_f1_per_tool_and_macro_f1() -> None:
    result = score(TRUTH, PREDICTED, LABELS, seed=0, resamples=10)
    expected = {
        "search": (0.5, 2 / 3, 4 / 7, 3, 4),
        "extract": (0.5, 0.5, 0.5, 2, 2),
        "research": (2 / 3, 2 / 3, 2 / 3, 3, 3),
        "browse": (1.0, 0.5, 2 / 3, 2, 1),
    }
    for tool, (precision, recall, f1, support, predicted) in expected.items():
        got = result.per_tool[tool]
        assert (got.precision, got.recall, got.f1) == pytest.approx((precision, recall, f1))
        assert (got.support, got.predicted) == (support, predicted)
    assert result.macro_f1 == pytest.approx(101 / 168)
    assert result.accuracy == pytest.approx(0.6)
    assert result.n == 10


def test_macro_f1_averages_only_the_tools_the_set_holds() -> None:
    truth = ["search", "search", "research", "research"]
    predicted = ["search", "extract", "research", "research"]
    assert macro_f1(truth, predicted, LABELS) == pytest.approx((2 / 3 + 1.0) / 2)


def test_a_tool_never_predicted_has_zero_precision_not_an_error() -> None:
    result = score(["browse", "search"], ["search", "search"], LABELS, seed=0, resamples=10)
    assert result.per_tool["browse"].precision == 0.0
    assert result.per_tool["browse"].recall == 0.0
    assert result.per_tool["research"].support == 0


def test_the_ordinal_order_runs_from_browse_to_research() -> None:
    assert ORDER == ("browse", "extract", "search", "research")


@pytest.mark.parametrize(
    ("a", "b", "linear", "soft"),
    [
        ("search", "research", 1 / 3, 0.25),
        ("research", "search", 1 / 3, 0.25),
        ("extract", "search", 1 / 3, 0.5),
        ("browse", "search", 2 / 3, 2 / 3),
        ("browse", "research", 1.0, 1.0),
        ("search", "search", 0.0, 0.0),
    ],
)
def test_ordinal_cost_by_distance_with_search_and_research_close(a: str, b: str, linear: float, soft: float) -> None:
    assert ordinal_cost(a, b, soft=False) == pytest.approx(linear)
    assert ordinal_cost(a, b, soft=True) == pytest.approx(soft)


def test_ordinal_scores_and_the_shares_routed_below_and_above() -> None:
    result = ordinal_scores(TRUTH, PREDICTED)
    assert result.linear == pytest.approx(1 - 4 / 30)
    assert result.soft == pytest.approx(0.85)
    assert result.below == pytest.approx(0.1)
    assert result.above == pytest.approx(0.3)


def test_quadratic_kappa_on_a_known_table() -> None:
    assert quadratic_kappa(["browse", "research"], ["research", "browse"]) == pytest.approx(-1.0)
    assert quadratic_kappa(TRUTH, TRUTH) == pytest.approx(1.0)


def test_quadratic_kappa_equals_the_reference_implementation() -> None:
    rank = {tool: index for index, tool in enumerate(ORDER)}
    expected = cohen_kappa_score(
        [rank[t] for t in TRUTH], [rank[p] for p in PREDICTED], weights="quadratic", labels=[0, 1, 2, 3]
    )
    assert quadratic_kappa(TRUTH, PREDICTED) == pytest.approx(expected)


def test_quadratic_kappa_weighs_only_the_tools_either_side_holds() -> None:
    truth = ["search", "research", "research", "search"]
    predicted = ["search", "research", "search", "search"]
    expected = cohen_kappa_score([0, 1, 1, 0], [0, 1, 0, 0], weights="quadratic", labels=[0, 1])
    assert quadratic_kappa(truth, predicted) == pytest.approx(expected)


def test_the_bootstrap_interval_is_the_same_for_a_seed() -> None:
    def metric(truth: Sequence[str], predicted: Sequence[str]) -> float:
        return macro_f1(truth, predicted, LABELS)

    first = bootstrap_interval(TRUTH, PREDICTED, metric, seed=7, resamples=200)
    assert first == bootstrap_interval(TRUTH, PREDICTED, metric, seed=7, resamples=200)
    assert first != bootstrap_interval(TRUTH, PREDICTED, metric, seed=8, resamples=200)
    low, high = first
    assert 0.0 <= low <= macro_f1(TRUTH, PREDICTED, LABELS) <= high <= 1.0


def test_score_carries_its_seeded_interval() -> None:
    first = score(TRUTH, PREDICTED, LABELS, seed=3, resamples=100)
    assert first.macro_f1_ci95 == score(TRUTH, PREDICTED, LABELS, seed=3, resamples=100).macro_f1_ci95


def test_an_empty_set_is_refused() -> None:
    with pytest.raises(ValueError, match="no rows"):
        score([], [], LABELS, seed=0, resamples=10)


def test_bootstrap_keeps_the_reference_tools_when_a_draw_omits_the_rare_tool() -> None:
    result = score(["search"] * 9 + ["research"], ["search"] * 10, LABELS, seed=0, resamples=1000)
    assert result.macro_f1 == pytest.approx(9 / 19)
    assert result.macro_f1_ci95 == pytest.approx((7 / 17, 0.5))
