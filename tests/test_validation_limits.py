"""The report's groups, and the limits a release file sets on quality, cost and time."""

from pathlib import Path
from typing import Any, Literal, get_args

import pytest
from pydantic import ValidationError

from tests.fixtures import SCORER, agent_response, model_turn, prompt, verdict, web_call
from tests.test_validation_changes import BOTH_MODELS, changes, present
from tests.test_validation_report import BASE, CANDIDATE, SOL, Part, answers, failed, report
from webench.models import AgentConfig
from webench.stats import PairedDiff
from webench.validation.changes import Change, Share
from webench.validation.limits import check_limits
from webench.validation.report import Group, ValidationReport
from webench.validation.thresholds import Thresholds

Measure = Literal["quality", "cost", "time"]
MEASURES: tuple[Measure, ...] = get_args(Measure)
SONNET = "claude-sonnet-5-5"
NOISE = 1e-12


def diff(low: float, high: float, *, questions: int = 200) -> PairedDiff:
    """Two models' quality difference with that 95% interval, its mean a quarter of the way up."""
    return PairedDiff(
        n=2 * questions,
        mean_diff=low + (high - low) / 4,
        ci95=(low, high),
        significant=low > 0 or high < 0,
        seed=0,
        resamples=4000,
        questions=questions,
    )


def change(
    low: float = -0.05,
    high: float = 0.05,
    *,
    total: float = 0.01,
    total_range: tuple[float, float] = (-0.04, 0.06),
    unpriced_steps: int = 0,
    questions: int = 200,
) -> Change:
    """Two models' cost or time change whose typical answer has the 95% interval ``low`` to ``high``."""
    typical = Share(change=low + (high - low) / 4, ci95=(low, high))
    sums = Share(change=total, ci95=total_range)
    return Change(
        questions=questions,
        pairs=2 * questions,
        base=1.0,
        candidate=1.0,
        typical=typical,
        total=sums,
        typical_pairs=2 * questions,
        unpriced_steps=unpriced_steps,
    )


def worse(measure: Measure, near: float, far: float, *, questions: int = 200) -> dict[str, Any]:
    """The part of a report or group where the candidate is worse on ``measure`` by ``near`` to ``far``: a quality
    loss, or a rise in cost or time, compared on that many ``questions``."""
    quality = measure == "quality"
    return {measure: diff(-far, -near, questions=questions) if quality else change(near, far, questions=questions)}


def group(name: str = SONNET, kind: str = "model", questions: int = 2, **parts: Any) -> Group:
    """A group within every limit used here, except for the ``parts`` given."""
    fine = {"quality": diff(-0.01, 0.01), "cost": change(-0.01, 0.01), "time": change(-0.01, 0.01)}
    return Group.model_validate({"kind": kind, "name": name, "questions": questions, **fine, **parts})


def compared(tmp_path: Path, stage: str = "half", **parts: Any) -> ValidationReport:
    """A report the gate passes without limits, within a 0.02 limit on every measure except for the ``parts`` given."""
    made = report(tmp_path, answers(BASE), answers(CANDIDATE, 8.0), stage=stage, resamples=10)
    fine = {"quality": diff(-0.01, 0.01), "cost": change(-0.01, 0.01), "time": change(-0.01, 0.01)}
    update = {"groups": [], **fine, **parts}
    return made.model_copy(update={"pooled": update.pop("quality"), **update})


def verdicts(made: ValidationReport, thresholds: Thresholds) -> dict[str, str]:
    return {result.measure: result.verdict for result in check_limits(made, thresholds)}


def answered(config: AgentConfig, question: str, score: float, dollars: float, seconds: float) -> Part:
    steps = [model_turn(dollars / 4, latency_s=seconds / 4), web_call(cost=dollars * 3 / 4, latency_s=seconds * 3 / 4)]
    made = agent_response(question, config, steps=steps)
    return [made], [verdict(made, coverage=score)]


def test_groups_give_each_model_and_each_kind_of_question_its_own_quality_cost_and_time(tmp_path: Path) -> None:
    candidates = [
        answered(CANDIDATE, "q1", 8.0, 0.20, 15.0),
        *(answered(CANDIDATE, question, 4.0, 0.05, 40.0) for question in ("q2", "q3")),
        answered(SOL[1], "q1", 6.0, 0.40, 5.0),
        *(answered(SOL[1], question, 3.0, 0.10, 20.0) for question in ("q2", "q3")),
    ]
    bases = [
        answered(config, question, 5.0, 0.10, 10.0) for config in (BASE, SOL[0]) for question in ("q1", "q2", "q3")
    ]
    only_on_base = answered(BASE, "q4", 5.0, 0.10, 10.0)
    questions = [
        prompt("p1", "extract", split="pick"),
        prompt("q1", "search"),
        prompt("q2"),
        prompt("q3"),
        prompt("q4"),
    ]
    made = report(
        tmp_path, *bases, *candidates, only_on_base, configs=(*SOL, BASE, CANDIDATE), prompts=questions, stage="full"
    )

    assert [(g.kind, g.name) for g in made.groups[:2]] == [("model", m.model) for m in made.models]
    assert [(g.kind, g.name) for g in made.groups[2:]] == [("tool", "research"), ("tool", "search")]
    found = {g.name: g for g in made.groups}
    assert {name: g.questions for name, g in found.items()} == {SONNET: 4, "gpt-6.1-sol": 4, "research": 3, "search": 1}
    # name: pairs, quality difference and its interval, then the total and typical change of cost and of time
    expected = {
        SONNET: (3, 0.033333, (-0.1, 0.3), (0.0, -0.206299), (2.166667, 1.884499)),
        "gpt-6.1-sol": (3, -0.1, (-0.2, 0.1), (1.0, 0.587401), (0.5, 0.259921)),
        "research": (4, -0.15, (-0.15, -0.15), (-0.25, -0.292893), (2.0, 1.828427)),
        "search": (2, 0.2, (0.2, 0.2), (2.0, 1.828427), (0.0, -0.133975)),
    }
    for name, (pairs, mean_diff, ci95, cost, time) in expected.items():
        quality = found[name].quality
        assert quality is not None and (quality.n, quality.mean_diff) == pytest.approx((pairs, mean_diff), abs=1e-6)
        assert quality.ci95 == pytest.approx(ci95)
        assert changes(present(found[name].cost)) == pytest.approx(cost, abs=1e-6)
        assert changes(present(found[name].time)) == pytest.approx(time, abs=1e-6)


@pytest.mark.parametrize(
    ("scorer_version", "quality"),
    [
        pytest.param(SCORER, {SONNET: (4, -0.125), "research": (2, 0.0), "search": (2, -0.25)}, id="judged"),
        pytest.param(None, {SONNET: None, "research": None, "search": None}, id="no scorer version"),
    ],
)
def test_groups_count_a_failed_answer_as_0_and_have_no_quality_without_a_scorer_version(
    tmp_path: Path, scorer_version: str | None, quality: dict[str, tuple[int, float] | None]
) -> None:
    steps = [model_turn(0.03, latency_s=3.0), web_call(cost=0.06, latency_s=6.0)]
    broken = agent_response("q4", CANDIDATE, steps=steps, status="vendor_error")
    parts: list[Part] = [answers(BASE, 5.0), answers(CANDIDATE, 5.0, "q1 q2 q3"), ([broken], [])]
    made = report(tmp_path, *parts, scorer_version=scorer_version)
    found: dict[str, Any] = {g.name: g.quality and (g.quality.n, g.quality.mean_diff) for g in made.groups}
    assert found == {name: pair and pytest.approx(pair) for name, pair in quality.items()}
    # The other answers cost $0.03 and took 3 s; the failed one cost $0.09 and took 9 s.
    for measure in ("cost", "time"):
        totals = {g.name: present(getattr(g, measure)).total.change for g in made.groups}
        assert totals == pytest.approx({SONNET: 0.5, "research": 0.0, "search": 1.0})


@pytest.mark.parametrize(
    ("limit", "low", "high", "expected"),
    [
        (0.02, -0.02, 0.01, "passed"),
        (0.02, -0.02 - NOISE, 0.01, "passed"),
        (0.02, -0.020001, 0.01, "not_shown"),
        (0.02, -0.0201, 0.01, "not_shown"),
        (0.02, -0.05, -0.02, "not_shown"),
        (0.02, -0.05, -0.02 - NOISE, "not_shown"),
        (0.02, -0.05, -0.020001, "failed"),
        (0.02, -0.05, -0.0201, "failed"),
        (0.02, -0.015, -0.005, "passed"),
        (0.02, 0.03, 0.05, "passed"),
        (0.02, -0.02 - NOISE, -0.02 - NOISE, "passed"),
        (0.05, -0.05, -0.0201, "passed"),
        (0.05, -0.0501, 0.01, "not_shown"),
        (0.05, -0.08, -0.0501, "failed"),
    ],
)
def test_quality_passes_only_when_its_whole_range_is_within_the_limit_and_fails_only_when_it_is_all_past_it(
    tmp_path: Path, limit: float, low: float, high: float, expected: str
) -> None:
    quality = diff(low, high)
    (result,) = check_limits(compared(tmp_path, quality=quality), Thresholds(max_quality_loss=limit))
    assert (result.measure, result.verdict, result.limit) == ("quality", expected, limit)
    assert (result.change, result.ci95, result.total) == (quality.mean_diff, (low, high), None)
    assert bool(result.reasons) == (expected != "passed")


@pytest.mark.parametrize("measure", ["cost", "time"])
@pytest.mark.parametrize(
    ("limit", "low", "high", "expected"),
    [
        (0.1, -0.05, 0.1, "passed"),
        (0.1, -0.05, 0.1 + NOISE, "passed"),
        (0.1, -0.05, 0.100001, "not_shown"),
        (0.1, 0.02, 0.11, "not_shown"),
        (0.1, 0.1, 0.3, "not_shown"),
        (0.1, 0.1 + NOISE, 0.3, "not_shown"),
        (0.1, 0.100001, 0.3, "failed"),
        (0.1, 0.11, 0.3, "failed"),
        (0.1, 0.02, 0.08, "passed"),
        (0.1, -0.5, -0.3, "passed"),
        (0.25, 0.11, 0.25, "passed"),
        (0.25, 0.11, 0.26, "not_shown"),
        (0.25, 0.26, 0.4, "failed"),
    ],
)
def test_cost_and_time_are_held_to_the_limit_by_the_typical_answers_range(
    tmp_path: Path, measure: str, limit: float, low: float, high: float, expected: str
) -> None:
    ours = change(low, high)
    other = {"cost": "time", "time": "cost"}[measure]
    parts: dict[str, Any] = {measure: ours, other: change(0.02, 0.9, total=0.5)}
    made = compared(tmp_path, **parts)
    (result,) = check_limits(made, Thresholds.model_validate({f"max_{measure}_rise": limit}))
    assert (result.measure, result.verdict, result.limit) == (measure, expected, limit)
    assert (result.change, result.ci95, result.total) == (ours.typical.change, (low, high), 0.01)
    assert bool(result.reasons) == (expected != "passed")


@pytest.mark.parametrize("measure", ["cost", "time"])
@pytest.mark.parametrize(
    ("total", "total_range", "of_cost", "of_time"),
    [
        pytest.param(0.1, (0.02, 0.3), "passed", "passed", id="at the limit"),
        pytest.param(0.1 + NOISE, (0.02, 0.3), "passed", "passed", id="off the limit by noise"),
        pytest.param(0.100001, (0.02, 0.3), "not_shown", "passed", id="just over"),
        pytest.param(0.11, (0.02, 0.3), "not_shown", "passed", id="over"),
        pytest.param(0.4, (0.1, 0.9), "not_shown", "passed", id="range from the limit"),
        pytest.param(0.4, (0.1 + NOISE, 0.9), "not_shown", "passed", id="range from the limit, off by noise"),
        pytest.param(0.4, (0.100001, 0.9), "failed", "failed", id="range just over"),
        pytest.param(0.4, (0.11, 0.9), "failed", "failed", id="range over"),
        pytest.param(-0.2, (-0.4, 0.3), "passed", "passed", id="less"),
    ],
)
def test_the_measured_total_over_the_limit_keeps_only_cost_from_passing_and_fails_both_once_its_whole_range_is_over(
    tmp_path: Path, measure: str, total: float, total_range: tuple[float, float], of_cost: str, of_time: str
) -> None:
    expected = {"cost": of_cost, "time": of_time}[measure]
    parts: dict[str, Any] = {measure: change(-0.05, 0.05, total=total, total_range=total_range)}
    made = compared(tmp_path, **parts)
    (result,) = check_limits(made, Thresholds.model_validate({f"max_{measure}_rise": 0.1}))
    assert (result.verdict, result.total, result.ci95) == (expected, total, (-0.05, 0.05))
    assert bool(result.reasons) == (expected != "passed")


@pytest.mark.parametrize(
    ("cost", "groups"),
    [
        pytest.param(change(-0.01, 0.01, unpriced_steps=1), [], id="within the limit"),
        pytest.param(change(0.11, 0.3, unpriced_steps=1), [], id="typical past it"),
        pytest.param(change(total=0.4, total_range=(0.11, 0.9), unpriced_steps=1), [], id="total past it"),
        pytest.param(change(-0.01, 0.01, unpriced_steps=1), [group(cost=change(0.11, 0.3))], id="a group past it"),
    ],
)
def test_an_unpriced_step_makes_cost_not_shown_and_leaves_quality_and_time_alone(
    tmp_path: Path, cost: Change, groups: list[Group]
) -> None:
    made = compared(tmp_path, cost=cost, groups=groups, time=change(0.11, 0.3, unpriced_steps=1))
    limits = Thresholds(max_quality_loss=0.02, max_cost_rise=0.1, max_time_rise=0.1)
    quality, unpriced, time = check_limits(made, limits)
    assert (quality.verdict, unpriced.verdict, time.verdict) == ("passed", "not_shown", "failed")
    assert (unpriced.ci95, unpriced.total) == (cost.typical.ci95, cost.total.change) and unpriced.reasons


PAST_TOTAL = change(-0.01, 0.01, total=0.4, total_range=(0.03, 0.9))
GROUP_CASES = [
    *(
        pytest.param(measure, [group(**worse(measure, near, 0.08))], {}, named, id=f"{measure} from {near}")
        for measure in MEASURES
        for near, named in ((0.03, {SONNET}), (0.0201, {SONNET}), (0.02 + NOISE, set()), (0.02, set()), (0.01, set()))
    ),
    *(
        pytest.param(
            measure, [group(**worse(measure, 0.03, 0.08, questions=1))], {}, set(), id=f"{measure}, 1 question"
        )
        for measure in MEASURES
    ),
    pytest.param("quality", [group(quality=None)], {}, set(), id="quality not compared"),
    pytest.param("cost", [group(cost=None)], {}, set(), id="cost not compared"),
    pytest.param("time", [group(time=None)], {}, set(), id="time not compared"),
    *(
        pytest.param(
            measure,
            [group(**worse(measure, 0.03, 0.08)), group("research", "tool", **worse(measure, 0.03, 0.5))],
            worse(measure, 0.01, 0.05),
            {SONNET, "research"},
            id=f"{measure} of two groups, the whole not shown",
        )
        for measure in MEASURES
    ),
    pytest.param("cost", [group(cost=PAST_TOTAL)], {}, set(), id="total cost"),
    pytest.param("time", [group("research", "tool", time=PAST_TOTAL)], {}, set(), id="total time"),
    pytest.param(
        "cost", [group(cost=change(0.03, 0.08, unpriced_steps=1))], {}, set(), id="cost with an unpriced step"
    ),
]


@pytest.mark.parametrize(("measure", "groups", "whole", "named"), GROUP_CASES)
def test_a_group_shown_past_a_limit_fails_that_measure_and_is_named(
    tmp_path: Path, measure: Measure, groups: list[Group], whole: dict[str, Any], named: set[str]
) -> None:
    made = compared(tmp_path, groups=[group("gpt-6.1-sol"), *groups, group("extract", "tool")], **whole)
    limits = Thresholds(max_quality_loss=0.02, max_cost_rise=0.02, max_time_rise=0.02)
    results = {result.measure: result for result in check_limits(made, limits)}
    expected = {name: "failed" if named and name == measure else "passed" for name in MEASURES}
    assert {name: result.verdict for name, result in results.items()} == expected
    reasons = " ".join(results[measure].reasons)
    assert {name for name in (SONNET, "research", "gpt-6.1-sol", "extract") if name in reasons} == named


@pytest.mark.parametrize(
    ("questions", "min_questions", "enough"),
    [(149, {"min_questions": 150}, False), (150, {"min_questions": 150}, True), (1, {}, False), (2, {}, True)],
)
def test_fewer_stage_questions_than_min_questions_never_show_a_limit_kept_and_still_show_one_broken(
    tmp_path: Path, questions: int, min_questions: dict[str, int], enough: bool
) -> None:
    slower = group(time=change(0.11, 0.3))
    made = compared(tmp_path, questions=questions, cost=change(0.11, 0.3), groups=[slower])
    limits = Thresholds(max_quality_loss=0.02, max_cost_rise=0.1, max_time_rise=0.1, **min_questions)
    kept = "passed" if enough else "not_shown"
    assert verdicts(made, limits) == {"quality": kept, "cost": "failed", "time": "failed"}
    assert all(result.reasons for result in check_limits(made, limits) if result.verdict != "passed")


@pytest.mark.parametrize(
    ("limits", "checked"),
    [
        ({}, []),
        ({"max_quality_loss": 0.02}, [("quality", 0.02)]),
        ({"max_cost_rise": 0.1}, [("cost", 0.1)]),
        ({"max_time_rise": 0.3}, [("time", 0.3)]),
        ({"max_time_rise": 0.3, "max_quality_loss": 0.02}, [("quality", 0.02), ("time", 0.3)]),
        (
            {"max_time_rise": 0.3, "max_cost_rise": 0.1, "max_quality_loss": 0.02},
            [("quality", 0.02), ("cost", 0.1), ("time", 0.3)],
        ),
    ],
)
def test_only_the_limits_set_are_checked_in_order_and_nothing_to_compare_is_not_shown_without_numbers(
    tmp_path: Path, limits: dict[str, float], checked: list[tuple[str, float]]
) -> None:
    thresholds = Thresholds.model_validate(limits)
    results = check_limits(compared(tmp_path / "none", quality=None, cost=None, time=None), thresholds)
    assert [(result.measure, result.limit) for result in results] == checked
    for result in results:
        assert (result.verdict, result.change, result.ci95, result.total) == ("not_shown", None, None, None)
        assert result.reasons
    assert verdicts(compared(tmp_path / "all"), thresholds) == {measure: "passed" for measure, _ in checked}


@pytest.mark.parametrize(
    ("setting", "refused", "taken"),
    [
        *(
            (setting, refused, 0.0001)
            for setting in ("max_quality_loss", "max_cost_rise", "max_time_rise")
            for refused in (0.0, -0.1, float("inf"))
        ),
        ("max_quality_loss", 1.01, 1.0),
        ("max_cost_rise", float("inf"), 5.0),
        ("max_time_rise", float("inf"), 5.0),
        ("min_questions", 1, 2),
        ("min_questions", 0, 150),
    ],
)
def test_thresholds_refuse_a_limit_that_is_not_above_0_and_finite_and_fewer_than_2_questions(
    setting: str, refused: float, taken: float
) -> None:
    assert getattr(Thresholds.model_validate({setting: taken}), setting) == taken
    with pytest.raises(ValidationError, match=setting):
        Thresholds.model_validate({setting: refused})


@pytest.mark.parametrize("answered_too", ["q1 q2 q3", ""], ids=["one question failed", "every question failed"])
def test_nothing_judged_gives_no_quality_comparison_when_both_sides_failed_a_question(
    tmp_path: Path, answered_too: str
) -> None:
    parts: list[Part] = []
    for config in BOTH_MODELS:
        parts.append(answers(config, 5.0, answered_too))
        parts += [failed(config, q, "vendor_error") for q in ("q1", "q2", "q3", "q4") if q not in answered_too]
    made = report(tmp_path, *parts, configs=BOTH_MODELS, scorer_version=None)
    assert made.pooled is None
    assert [model.diff for model in made.models] == [None, None]
