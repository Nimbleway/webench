"""The alone arm in the report, and the gate's regression interval and lift check past the pilot."""

from pathlib import Path

import pytest

from tests.fixtures import agent_config, agent_response, model_turn, verdict
from tests.test_validation_report import BASE, CANDIDATE, Part, answers, report
from webench.agent import prompt as agent_prompt
from webench.validation.gate import gate
from webench.validation.thresholds import Thresholds

ALONE = agent_config(
    side="alone",
    webrouter=None,
    router=None,
    release=None,
    arm="alone",
    prompt_sha256=agent_prompt.prompt_sha256("alone"),
)
ARMS = (BASE, CANDIDATE, ALONE)
NOT_CHECKED = "lift over alone not checked: the release file sets no [validation.gate] min_lift"


def alone(score: float, ids: str = "q1 q2 q3 q4") -> Part:
    made = [agent_response(i, ALONE, steps=[model_turn(0.01)]) for i in ids.split()]
    return made, [verdict(r, coverage=score) for r in made]


def three_arms(candidate: float = 8.0) -> list[Part]:
    return [answers(BASE, 7.0), answers(CANDIDATE, candidate), alone(5.0)]


def test_the_report_has_each_sides_lift_over_alone(tmp_path: Path) -> None:
    made = report(tmp_path, *three_arms(), configs=ARMS, stage="full")
    (model,) = made.models
    assert model.alone_config is not None and model.alone_config.name == ALONE.name
    assert model.lift is not None and model.lift.base is not None and model.lift.candidate is not None
    assert (model.lift.base.mean_diff, model.lift.candidate.mean_diff) == pytest.approx((0.2, 0.3))
    assert made.pooled_lift is not None and made.pooled_lift.candidate is not None
    assert made.pooled_lift.candidate.n == 4 and made.pooled_lift.candidate.mean_diff == pytest.approx(0.3)


def test_a_report_without_alone_has_no_lift(tmp_path: Path) -> None:
    made = report(tmp_path, answers(BASE), answers(CANDIDATE, 8.0), stage="full")
    assert made.models[0].alone_config is None and made.pooled_lift is None


def test_the_alone_arm_is_held_to_answered_and_judged_but_not_to_a_router(tmp_path: Path) -> None:
    made = report(tmp_path, *three_arms(), configs=ARMS, stage="half")
    assert gate(made, Thresholds()).failures == []
    unanswered = report(
        tmp_path / "unanswered", answers(BASE), answers(CANDIDATE, 8.0), alone(5.0, "q1"), configs=ARMS, stage="half"
    )
    assert gate(unanswered, Thresholds()).failures == [
        "claude-sonnet-5-5@alone: 25% answered, under 95%",
        "claude-sonnet-5-5@alone: 25% of its questions judged, under 95%",
    ]


def test_full_without_min_lift_passes_and_says_the_lift_was_not_checked(tmp_path: Path) -> None:
    result = gate(report(tmp_path, *three_arms(), configs=ARMS, stage="full"), Thresholds())
    assert (result.passed, result.notes.count(NOT_CHECKED)) == (True, 1)


def test_half_never_checks_the_lift(tmp_path: Path) -> None:
    made = report(tmp_path, *three_arms(candidate=7.0), configs=ARMS, stage="half")
    result = gate(made, Thresholds(min_lift=0.5))
    assert (result.passed, result.notes) == (True, [])


@pytest.mark.parametrize(
    ("min_lift", "failures"),
    [(0.3, []), (0.2, []), (0.4, ["full: candidate minus alone is 30.0 points over 4 pairs, under 40.0"])],
)
def test_full_holds_the_candidates_lift_over_alone_to_min_lift(
    tmp_path: Path, min_lift: float, failures: list[str]
) -> None:
    result = gate(report(tmp_path, *three_arms(), configs=ARMS, stage="full"), Thresholds(min_lift=min_lift))
    assert (result.failures, NOT_CHECKED in result.notes) == (failures, False)


def test_full_with_min_lift_and_no_alone_answers_fails(tmp_path: Path) -> None:
    made = report(tmp_path, answers(BASE), answers(CANDIDATE, 8.0), stage="full")
    assert gate(made, Thresholds(min_lift=0.1)).failures == [
        "full: no question was judged on both the candidate and alone, so its lift can't be held to 10.0 points"
    ]


def test_a_regression_the_interval_does_not_rule_out_at_full_passes(tmp_path: Path) -> None:
    parts = [answers(BASE), answers(CANDIDATE, 8.0, "q1 q2"), answers(CANDIDATE, 6.0, "q3 q4"), alone(5.0)]
    assert gate(report(tmp_path, *parts, configs=ARMS, stage="full"), Thresholds()).failures == []


def test_a_regression_wholly_below_zero_fails_full(tmp_path: Path) -> None:
    made = report(tmp_path, *three_arms(candidate=6.0), configs=ARMS, stage="full")
    assert gate(made, Thresholds()).failures == [
        "full: candidate minus base is -10.0 points (95% interval -10.0 to -10.0) over 4 pairs, wholly below 0"
    ]
