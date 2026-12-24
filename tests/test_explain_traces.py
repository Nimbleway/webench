"""``webench explain`` on what a trace may say about each call: when it was issued and ran, and what its result added to
the model's context. Each expected value is worked by hand; what a trace leaves out is listed, never counted as 0."""

from typing import Any

import pytest
from pydantic import ValidationError

from tests.test_explain import both, call, given
from webench.explain.markdown import render
from webench.explain.models import ExplainCall
from webench.explain.report import ExplainReport, explain
from webench.explain.usage import ArmSummary


def timed(start: float, seconds: float, issued: float | None = None, **extra: Any) -> dict[str, Any]:
    return call(start_s=start, latency_s=seconds, issued_s=issued, **extra)


def arm(report: ExplainReport, name: str = "new") -> ArmSummary:
    return next(one for one in report.arms if one.arm == name)


def missing(report: ExplainReport) -> dict[str, tuple[int, int]]:
    return {gap.what: (gap.missing, gap.of) for gap in report.gaps if gap.arm == "new"}


def test_calls_that_waited_in_line_are_told_from_calls_that_overlapped() -> None:
    in_line = [timed(0, 4, 0), timed(4, 3, 0)]  # the second waits 4 s; side by side they'd end at 4, not 7
    overlapping = [timed(10, 2, 10), timed(11, 2, 10)]  # the second waits 1 s; side by side they'd end at 12, not 13
    refused = call(status="refused", latency_s=None)
    (row,) = arm(explain(given(both({"calls": [*in_line, *overlapping, refused]})))).web_time
    assert (row.answers, row.left_out, row.grouped_by) == (6, 0, "issue time")
    assert row.work_s == pytest.approx(4 + 3 + 2 + 2)
    assert row.clock_s == pytest.approx(7 + 3)
    assert row.waited_s == pytest.approx(4 + 1)
    assert row.most_saved_s == pytest.approx(3 + 1)


def test_a_call_issued_after_a_result_came_back_could_not_have_run_beside_it() -> None:
    (row,) = arm(explain(given(both({"calls": [timed(0, 4, 0), timed(4.1, 3, 4.1)]})))).web_time
    assert (row.waited_s, row.most_saved_s) == pytest.approx((0, 0))


def test_without_issue_times_back_to_back_calls_are_grouped_and_waiting_is_missing() -> None:
    calls = [timed(0, 4), timed(4.2, 3), timed(9, 1)]  # the first two are 0.2 s apart, the third 1.8 s later
    report = explain(given(both({"calls": calls})))
    (row,) = arm(report).web_time
    assert (row.grouped_by, row.waited_s) == ("start time", None)
    assert row.most_saved_s == pytest.approx(7.2 - 4)
    assert any("issued_s" in what for what in report.not_recorded)
    assert "a guess that can group too many calls or too few" in render(report)


def test_an_answer_with_an_untimed_call_is_left_out_of_the_web_time_and_counted_as_missing() -> None:
    answers = both({"calls": [timed(0, 4, 0)]})
    answers[0]["calls"] = [timed(0, 40, 0), call(latency_s=None)]
    report = explain(given(answers))
    (row,) = arm(report).web_time
    assert (row.answers, row.left_out, row.work_s) == pytest.approx((5, 1, 4))
    assert missing(report)["calls with no start time or duration"] == (1, 7)


def test_web_time_is_reported_by_setup() -> None:
    answers = [
        {**one, "setup": setup, "calls": [timed(0, seconds, 0)]}
        for setup, seconds in (("a", 2), ("b", 5))
        for one in both({})
    ]
    rows = arm(explain(given(answers))).web_time
    assert {row.setup: row.work_s for row in rows} == pytest.approx({"a": 2, "b": 5})


def test_new_tokens_split_by_what_the_call_was_for_with_markup_taken_out() -> None:
    calls = [
        call(result_tokens=1000),
        call("extract", result_tokens=5000, markup_tokens=2000),
        call("fetch_more", role="page", result_tokens=800, markup_tokens=300),
        call("status", role="poll", result_tokens=50),
        call("research", result_tokens=400),
        call(status="error", result_tokens=30),
    ]
    new = arm(explain(given(both({"calls": calls})))).new_tokens
    assert new is not None
    assert (new.search, new.page, new.paging, new.polling, new.other) == (1000, 3000, 500, 50, 430)
    assert (new.markup, new.total) == (2300, 7280)


def test_uncounted_markup_stays_in_the_page_text_and_is_not_shown_as_0() -> None:
    calls = [call("extract", result_tokens=5000, markup_tokens=2000), call("extract", result_tokens=1000)]
    report = explain(given(both({"calls": calls})))
    new = arm(report).new_tokens
    assert new is not None
    assert (new.page, new.markup, new.total) == (6000, None, 6000)
    assert missing(report)["pages with no markup count"] == (6, 12)


def test_an_answer_with_an_uncounted_result_is_left_out_of_the_new_tokens() -> None:
    answers = both({"calls": [call(result_tokens=1000)]})
    answers[0]["calls"] = [call(result_tokens=9000), call()]
    report = explain(given(answers))
    new = arm(report).new_tokens
    assert new is not None
    assert (new.answers, new.left_out, new.search) == (5, 1, 1000)
    assert missing(report)["calls with no result tokens"] == (1, 7)


def test_a_trace_with_none_of_it_gets_no_section_and_one_line_for_each_field() -> None:
    report = explain(given(both({})))
    text = render(report)
    assert (arm(report).web_time, arm(report).new_tokens) == ([], None)
    assert "### Time on the web" not in text and "### New tokens" not in text
    assert [text.count(f"(`{field}`)") for field in ("start_s", "issued_s", "result_tokens", "markup_tokens")] == [
        1
    ] * 4


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"issued_s": 2.0, "start_s": 1.0}, "issued_s"),
        ({"result_tokens": 5, "markup_tokens": 6}, "markup_tokens"),
        ({"markup_tokens": 6}, "markup_tokens"),
    ],
)
def test_a_call_whose_parts_do_not_fit_is_refused(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ExplainCall(tool="search", **fields)


def test_the_time_change_is_split_by_what_was_running_and_adds_up() -> None:
    new = [timed(1, 4), timed(3, 4, method="extract"), timed(20, 1, role="page"), timed(21, 6, role="poll")]
    old = [timed(1, 3)]
    answers = [
        {**one, "setup": setup, "latency_s": seconds if one["arm"] == "new" else 10.0}
        for setup, seconds in (("a", 30.0), ("b", 40.0))
        for one in both({"calls": new}, {"calls": old})
    ]
    report = explain(given(answers))
    time = report.contrasts[0].time
    assert time is not None
    assert {part.kind: part.later_s for part in time.parts} == pytest.approx(
        {"search": 2 + 2 / 2, "extract": 2 + 2 / 2, "paging": 1, "polling": 6, "the agent itself": 35 - 13}
    )
    assert {part.kind: part.change.mean_diff for part in time.parts} == pytest.approx(
        {"search": 0, "extract": 3, "paging": 1, "polling": 6, "the agent itself": 22 - 7}
    )
    assert time.change_s == pytest.approx(25)
    assert next(part for part in time.parts if part.kind == "the agent itself").by_setup == pytest.approx(
        {"a": 10, "b": 20}
    )
    assert all(check.passed for check in report.checks)
    assert "Total +25.0 s per answer, over 12 pairs." in render(report)


def test_a_pair_with_an_untimed_call_is_left_out_of_the_time_split() -> None:
    answers = both({"calls": [timed(0, 4)]}, {"calls": []})
    answers[0]["calls"] = [timed(0, 4), call(latency_s=None)]
    report = explain(given(answers))
    time = report.contrasts[0].time
    assert time is not None
    assert (time.pairs, time.left_out) == (5, 1)
    assert explain(given(both({}))).contrasts[0].time is None
