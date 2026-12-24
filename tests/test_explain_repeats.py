"""``webench explain`` on questions asked more than once. Four questions, whose gaps are +4, -4, +2, -2 the first time
and +6, -2, -4, 0 the second, so every figure can be worked by hand."""

import math
from typing import Any

import pytest

from tests.test_explain import answer, given, only
from webench.explain.markdown import render
from webench.explain.repeats import RerunNoise
from webench.explain.report import explain

GAPS = {"q0": (4.0, 6.0), "q1": (-4.0, -2.0), "q2": (2.0, -4.0), "q3": (-2.0, 0.0)}


def asked_twice(**extra: Any) -> list[dict[str, Any]]:
    return [
        one
        for question, gaps in GAPS.items()
        for repeat, gap in enumerate(gaps)
        for one in (
            answer(question, "new", 80.0 + gap, repeat=repeat, **extra),
            answer(question, "old", 80.0, repeat=repeat, **extra),
        )
    ]


def noise_of(answers: list[dict[str, Any]]) -> RerunNoise:
    noise = only(explain(given(answers))).rerun_noise
    assert noise is not None
    return noise


def test_an_arm_against_itself_and_the_part_of_the_gap_that_is_not_noise() -> None:
    noise = noise_of(asked_twice())
    assert (noise.questions, noise.cases) == (4, 4)
    # the new arm moves by 2, 2, 6 and 2 between repeats: variances 2, 2, 18, 2, whose mean is 6; the old one never does
    assert (noise.later_sd, noise.reference_sd) == pytest.approx((math.sqrt(6), 0.0))
    assert noise.gap_variance == pytest.approx((10 + 14) / 2)  # both repeats' gaps have mean 0
    assert noise.true_gap_variance == pytest.approx((4 * 6 + 4 * 2 - 2 * 4 + 0) / 4)
    assert noise.true_gap_variance_ci95[0] <= noise.true_gap_variance <= noise.true_gap_variance_ci95[1]


def test_choosing_on_one_repeat_is_scored_on_the_other() -> None:
    noise = noise_of(asked_twice())
    # over always old: q0 and q2 chosen on the first repeat (+6, -4 on the second), q0 on the second (+4 on the first)
    assert noise.gain_over_reference.mean_diff == pytest.approx(((6 - 4) / 4 + 4 / 4) / 2)
    # over always new: q1 and q3 on the first repeat (+2, 0 on the second), q1 and q2 on the second (+4, -2)
    assert noise.gain_over_later.mean_diff == pytest.approx(((2 + 0) / 4 + (4 - 2) / 4) / 2)
    # with hindsight: (4 + 2) / 4 and 6 / 4 over old, (4 + 2) / 4 and (2 + 4) / 4 over new
    assert (noise.most_over_reference, noise.most_over_later) == pytest.approx((1.5, 1.5))


def test_a_shift_of_every_answer_between_repeats_is_not_taken_for_a_true_gap() -> None:
    answers = asked_twice()
    for one in answers:
        if one["repeat"] == 1 and one["arm"] == "new":
            one["scores"] = {"quality": one["scores"]["quality"] + 10}
    assert noise_of(answers).true_gap_variance == pytest.approx(6.0)


def test_setups_that_answer_one_question_are_drawn_together() -> None:
    one, two = noise_of(asked_twice()), noise_of([*asked_twice(setup="a"), *asked_twice(setup="b")])
    assert (two.questions, two.cases) == (4, 8)
    assert two.true_gap_variance == pytest.approx(one.true_gap_variance)
    assert two.true_gap_variance_ci95 == pytest.approx(one.true_gap_variance_ci95)
    assert two.gain_over_later.ci95 == pytest.approx(one.gain_over_later.ci95)


def test_a_question_scored_in_one_repeat_only_is_left_out() -> None:
    answers = asked_twice()
    answers[-1]["scores"] = {"quality": None}  # q3, asked the second time, on the old arm
    noise = noise_of([*answers, answer("q4", "new", 0.0), answer("q4", "old", 100.0)])
    assert (noise.questions, noise.cases) == (3, 3)


def test_the_section_says_what_it_limits_and_gives_no_interval_over_few_questions() -> None:
    text = render(explain(given(asked_twice())))
    assert "not what a better answer than either could reach" in text
    assert "| 12 | 6 | 2.4 | +0.5, at most +1.5 | +0.8, at most +1.5 |" in text


def test_questions_asked_once_get_no_section() -> None:
    answers = [one for one in asked_twice() if one["repeat"] == 0]
    report = explain(given(answers))
    assert only(report).rerun_noise is None
    assert "### Rerun noise" not in render(report)
