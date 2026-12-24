"""``webench explain`` on how far a result can be trusted: whether one setup decides it, and how much of it is answers
that didn't finish. Each expected value is worked by hand."""

import pytest

from tests.test_explain import both, given, only
from webench.explain.markdown import render
from webench.explain.report import explain


def test_a_verdict_that_rests_on_one_setup_is_flagged() -> None:
    answers = [
        {**one, "setup": setup}
        for setup, quality in (("strong", 100.0), ("even", 80.0))
        for one in both({"quality": quality})
    ]
    report = explain(given(answers))
    quality = {row.setup: row for row in only(report).without_setup if row.measure == "quality"}
    assert only(report).comparisons[0].verdict == "better"
    assert only(report).comparisons[0].change.mean_diff == pytest.approx(10.0)
    without_strong, without_even = quality["strong"], quality["even"]
    assert without_strong.comparison is not None and without_even.comparison is not None
    assert without_strong.comparison.change.mean_diff == pytest.approx(0.0)
    assert without_even.comparison.change.mean_diff == pytest.approx(20.0)
    assert (without_strong.changes_verdict, without_even.changes_verdict) == (True, False)
    assert {row.measure for row in only(report).without_setup} == {"quality", "total_cost_usd", "latency_s"}
    assert "1 of 6 verdicts change" in render(report)
    assert "**now no clear difference**" in render(report)


def test_a_measure_only_one_setup_has_is_flagged_without_a_number() -> None:
    answers = [{**one, "setup": "timed"} for one in both({})]
    answers += [{**one, "setup": "untimed", "latency_s": None} for one in both({})]
    report = explain(given(answers))
    row = next(r for r in only(report).without_setup if (r.setup, r.measure) == ("timed", "latency_s"))
    assert (row.comparison, row.changes_verdict) == (None, True)
    assert "**only this setup has it**" in render(report)


def test_one_setup_has_nothing_to_leave_out() -> None:
    report = explain(given(both({})))
    assert only(report).without_setup == []
    assert "### Without each setup" not in render(report)


def test_finishing_is_reported_apart_from_the_score_of_the_pairs_both_finished() -> None:
    answers = both({"quality": 90.0})
    for one in answers[:4:2]:
        one["status"] = "timeout"  # two of six; each counts 0 in the result, and neither in the descriptive score
    report = explain(given(answers))
    done = only(report).finished
    assert (done.later, done.reference, done.change.mean_diff) == pytest.approx((4 / 6, 1.0, -2 / 6))
    assert (done.both_finished, done.later_score, done.reference_score) == (4, 90.0, 80.0)
    assert only(report).comparisons[0].change.mean_diff == pytest.approx((4 * 10 - 2 * 80) / 6)
    assert "descriptive only" in render(report)


def test_pairs_no_one_scored_leave_the_descriptive_score_missing() -> None:
    answers = both({"quality": None}, {"quality": None})
    answers[0]["status"] = "failed"
    report = explain(given(answers))
    done = only(report).finished
    assert (done.both_finished, done.later_score, done.reference_score) == (0, None, None)
    assert "– / –" in render(report)


def test_when_every_answer_finished_there_is_no_section_on_it() -> None:
    assert "### Answers finished" not in render(explain(given(both({}))))
