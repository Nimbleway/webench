"""How a validation report compares the two sides over every model at once: quality, cost and time, with one question
as one draw."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from tests.fixtures import agent_config, agent_response, model_turn, prompt, web_call
from tests.test_compare import scored
from tests.test_validation_report import BASE, CANDIDATE, SOL, Part, answers, failed, report
from webench.compare import compare_pooled
from webench.hashing import agent_config_hash
from webench.models import AgentConfig, ResponseStatus
from webench.stats import PairedDiff
from webench.validation.changes import Change
from webench.validation.report import ValidationReport

ASTRA = agent_config("gpt-6.2-astra", "base"), agent_config("gpt-6.2-astra", "candidate")
MODELS = [(BASE, CANDIDATE), SOL, ASTRA]
BOTH_MODELS = (BASE, CANDIDATE, *SOL)
Use = Callable[[AgentConfig, dict[str, float]], Part]


def pooled_diff(*gains: dict[str, float]) -> PairedDiff:
    """The pooled difference when each model's candidate gains that much quality per question over its base's 0.5."""
    sides = MODELS[: len(gains)]
    base = [(config, dict.fromkeys(gain, 5.0)) for (config, _), gain in zip(sides, gains, strict=True)]
    candidate = [
        (config, {question: 5.0 + 10 * gained for question, gained in gain.items()})
        for (_, config), gain in zip(sides, gains, strict=True)
    ]
    pairs = [(agent_config_hash(ours), agent_config_hash(theirs)) for theirs, ours in sides]
    return compare_pooled(pairs, scored(*base, *candidate), pairing="both_scored").diff


def spent(config: AgentConfig, dollars: dict[str, float], status: ResponseStatus = "ok") -> Part:
    """An answer per question that cost that much: a quarter on the model, the rest on the web."""
    return [
        agent_response(question, config, steps=[model_turn(cost / 4), web_call(cost=cost * 3 / 4)], status=status)
        for question, cost in dollars.items()
    ], []


def took(config: AgentConfig, seconds: dict[str, float], status: ResponseStatus = "ok") -> Part:
    """An answer per question that took that long: a quarter on the model, the rest on the web."""
    return [
        agent_response(
            question, config, steps=[model_turn(latency_s=s / 4), web_call(latency_s=s * 3 / 4)], status=status
        )
        for question, s in seconds.items()
    ], []


def present(change: Change | None) -> Change:
    assert change is not None
    return change


def changes(change: Change) -> tuple[float, float]:
    return change.total.change, change.typical.change


def test_the_pooled_quality_interval_of_models_that_agree_is_one_models_interval(tmp_path: Path) -> None:
    gained = {"q1": 7.0, "q2": 5.0, "q3": 4.0, "q4": 8.0}
    candidates = [answers(config, score, q) for config in (CANDIDATE, SOL[1]) for q, score in gained.items()]
    parts = [answers(BASE, 5.0), answers(SOL[0], 5.0), *candidates]
    made = report(tmp_path, *parts, configs=BOTH_MODELS, seed=7, resamples=500)
    alone = made.models[0].diff
    assert made.pooled is not None and alone is not None
    assert alone.ci95[0] < alone.ci95[1]
    assert made.pooled.ci95 == pytest.approx(alone.ci95)
    assert (made.pooled.n, made.pooled.mean_diff) == pytest.approx((8, 0.1))


def test_models_that_cancel_out_on_every_question_give_a_pooled_quality_interval_of_zero() -> None:
    questions = ["q1", "q2", "q3", "q4"]
    diff = pooled_diff(dict.fromkeys(questions, 0.2), dict.fromkeys(questions, -0.2))
    assert diff.ci95 == pytest.approx((0.0, 0.0), abs=1e-12)
    assert (diff.n, diff.mean_diff) == pytest.approx((8, 0.0), abs=1e-12)


def test_one_question_is_a_point_and_never_significant_however_many_models_answered_it() -> None:
    one = pooled_diff({"q1": 0.1}, {"q1": 0.2}, {"q1": 0.3})
    assert (one.n, one.mean_diff) == pytest.approx((3, 0.2))
    assert one.ci95 == pytest.approx((0.2, 0.2))
    assert not one.significant
    two = pooled_diff({"q1": 0.1, "q2": 0.1}, {"q1": 0.2, "q2": 0.2}, {"q1": 0.3, "q2": 0.3})
    assert two.ci95 == pytest.approx((0.2, 0.2)) and two.significant


@pytest.mark.parametrize(
    ("other_model", "mean_diff", "ci95"),
    [
        pytest.param(0.5, 0.3, (0.3, 0.3), id="both questions average the same"),
        pytest.param(0.2, 0.2, (0.15, 0.3), id="a mean of question means would be 0.225"),
    ],
)
def test_a_question_only_one_model_was_judged_on_counts_once_in_the_pooled_mean(
    other_model: float, mean_diff: float, ci95: tuple[float, float]
) -> None:
    diff = pooled_diff({"q1": 0.1, "q2": 0.3}, {"q1": other_model})
    assert (diff.n, diff.mean_diff) == pytest.approx((3, mean_diff))
    assert diff.ci95 == pytest.approx(ci95)


def test_cost_has_a_ratio_of_sums_and_a_log_average_over_model_and_web_steps(tmp_path: Path) -> None:
    made = report(tmp_path, spent(BASE, {"q1": 0.10, "q2": 0.30}), spent(CANDIDATE, {"q1": 0.10, "q2": 0.50}))
    cost = present(made.cost)
    assert (cost.base, cost.candidate) == pytest.approx((0.20, 0.30))
    assert changes(cost) == pytest.approx((0.5, 0.290994), abs=1e-6)
    # One draw in four is q1 twice and one in four q2 twice, so each interval ends at a single question's change.
    assert cost.total.ci95 == pytest.approx((0.0, 0.666667), abs=1e-6)
    assert cost.typical.ci95 == pytest.approx((0.0, 0.666667), abs=1e-6)
    assert (cost.questions, cost.pairs, cost.unpriced_steps) == (2, 2, 0)


@pytest.mark.parametrize(
    ("config", "status", "expected", "pairs"),
    [
        (CANDIDATE, "vendor_error", (1.0, 0.732051), 2),
        (BASE, "vendor_error", (-0.5, -0.422650), 2),
        (CANDIDATE, "our_error", (0.0, 0.0), 1),
        (BASE, "our_error", (0.0, 0.0), 1),
        (CANDIDATE, None, (0.0, 0.0), 1),
        (BASE, None, (0.0, 0.0), 1),
    ],
)
def test_failed_answers_count_in_cost_and_answers_lost_on_our_side_or_missing_do_not(
    tmp_path: Path, config: AgentConfig, status: ResponseStatus | None, expected: tuple[float, float], pairs: int
) -> None:
    other = BASE if config == CANDIDATE else CANDIDATE
    parts = [spent(other, {"q1": 0.10, "q2": 0.10}), spent(config, {"q1": 0.10})]
    if status is not None:
        parts.append(spent(config, {"q2": 0.30}, status))
    cost = present(report(tmp_path, *parts).cost)
    assert changes(cost) == pytest.approx(expected, abs=1e-6)
    assert (cost.pairs, cost.questions) == (pairs, pairs)


@pytest.mark.parametrize(
    ("config", "total", "means"),
    [(CANDIDATE, -0.5, (0.10, 0.05)), (BASE, 1.0, (0.05, 0.10))],
    ids=["candidate", "base"],
)
def test_a_failed_answer_that_cost_nothing_is_left_out_of_typical_only(
    tmp_path: Path, config: AgentConfig, total: float, means: tuple[float, float]
) -> None:
    other = BASE if config == CANDIDATE else CANDIDATE
    parts = [spent(other, {"q1": 0.10, "q2": 0.10}), spent(config, {"q1": 0.10}), failed(config, "q2", "vendor_error")]
    cost = present(report(tmp_path, *parts).cost)
    assert changes(cost) == pytest.approx((total, 0.0))
    assert cost.typical.ci95 == pytest.approx((0.0, 0.0))
    assert (cost.pairs, cost.questions) == (2, 2)
    assert (cost.base, cost.candidate) == pytest.approx(means)


def test_steps_without_a_price_are_counted_on_both_sides_and_add_nothing(tmp_path: Path) -> None:
    base = [
        agent_response("q1", BASE, steps=[model_turn(0.10), web_call(cost=None)]),
        agent_response("q2", BASE, steps=[model_turn(0.10)]),
        agent_response("q3", BASE, steps=[model_turn(0.70), web_call(cost=None)]),
    ]
    free_and_unpriced = [model_turn(None), web_call(cost=0.10), web_call(cost=0.0), web_call(cost=None)]
    candidate = [
        agent_response("q1", CANDIDATE, steps=free_and_unpriced),
        agent_response("q2", CANDIDATE, steps=[model_turn(0.10), web_call(cost=None)], status="vendor_error"),
        agent_response("q3", CANDIDATE, steps=[web_call(cost=None)], status="our_error"),
    ]
    cost = present(report(tmp_path, (base, []), (candidate, [])).cost)
    assert (cost.unpriced_steps, cost.pairs) == (4, 2)
    assert (cost.base, cost.candidate) == pytest.approx((0.10, 0.10))
    assert changes(cost) == pytest.approx((0.0, 0.0))


@pytest.mark.parametrize(
    ("base", "candidate", "enough"),
    [
        pytest.param({"q1": 0.10}, {"q2": 0.10}, (BASE, {"q2": 0.10}), id="nothing asked on both sides"),
        pytest.param({"q1": 0.0}, {"q1": 0.10, "q2": 0.10}, (BASE, {"q2": 0.10}), id="the base cost nothing"),
        pytest.param(
            {"q1": 0.10, "q2": 0.0, "q3": 0.10},
            {"q1": 0.0, "q2": 0.10},
            (CANDIDATE, {"q3": 0.10}),
            id="no answer cost something on both sides",
        ),
    ],
)
def test_cost_is_none_until_one_question_cost_something_on_both_sides(
    tmp_path: Path, base: dict[str, float], candidate: dict[str, float], enough: tuple[AgentConfig, dict[str, float]]
) -> None:
    parts = [spent(BASE, base), spent(CANDIDATE, candidate)]
    assert report(tmp_path / "none", *parts).cost is None
    assert report(tmp_path / "enough", *parts, spent(*enough)).cost is not None


def test_cost_and_time_need_no_scorer_version(tmp_path: Path) -> None:
    made = report(tmp_path, answers(BASE, None), answers(CANDIDATE, None), scorer_version=None)
    cost, time = present(made.cost), present(made.time)
    assert made.pooled is None
    assert (cost.pairs, cost.base, cost.candidate) == pytest.approx((4, 0.03, 0.03))
    assert (time.pairs, time.base, time.candidate) == pytest.approx((4, 3.0, 3.0))


def test_typical_time_averages_ratios_on_the_log_scale_and_total_compares_sums(tmp_path: Path) -> None:
    made = report(tmp_path, took(BASE, {"q1": 10.0, "q2": 40.0}), took(CANDIDATE, {"q1": 20.0, "q2": 20.0}))
    time = present(made.time)
    assert changes(time) == pytest.approx((-0.2, 0.0))
    assert (time.base, time.candidate) == pytest.approx((25.0, 20.0))
    assert (time.questions, time.pairs) == (2, 2)


def test_our_own_waiting_is_left_out_of_time(tmp_path: Path) -> None:
    base = agent_response("q1", BASE, steps=[web_call(latency_s=5.0, wait_s=2.0)])
    waits = [web_call(latency_s=5.0, wait_s=1.0), web_call(latency_s=4.0, wait_s=4.0)]
    candidate = agent_response("q1", CANDIDATE, steps=[model_turn(latency_s=2.0), *waits])
    time = present(report(tmp_path, ([base], []), ([candidate], [])).time)
    assert (time.base, time.candidate) == pytest.approx((3.0, 6.0))
    assert changes(time) == pytest.approx((1.0, 1.0))


@pytest.mark.parametrize("config", [CANDIDATE, BASE], ids=["candidate", "base"])
@pytest.mark.parametrize("status", ["vendor_error", "our_error", None])
def test_a_question_not_answered_ok_on_both_sides_is_left_out_of_time(
    tmp_path: Path, config: AgentConfig, status: ResponseStatus | None
) -> None:
    other = BASE if config == CANDIDATE else CANDIDATE
    trouble = [took(other, {"q2": 10.0})]
    if status is not None:
        trouble.append(took(config, {"q2": 90.0}, status))
    answered = [took(BASE, {"q1": 10.0}), took(CANDIDATE, {"q1": 20.0})]
    time = present(report(tmp_path / "one", *answered, *trouble).time)
    assert (time.questions, time.pairs) == (1, 1)
    assert (time.base, time.candidate) == pytest.approx((10.0, 20.0))
    assert report(tmp_path / "none", *trouble).time is None


@pytest.mark.parametrize(("measure", "use"), [("cost", spent), ("time", took)])
def test_typical_and_total_intervals_draw_whole_questions(tmp_path: Path, measure: str, use: Use) -> None:
    base = {"q1": 0.10, "q2": 0.30, "q3": 0.20, "q4": 0.40}
    candidate = {"q1": 0.20, "q2": 0.30, "q3": 0.10, "q4": 0.70}
    one_model = [use(BASE, base), use(CANDIDATE, candidate)]
    alone = present(getattr(report(tmp_path / "alone", *one_model), measure))
    agreeing = [*one_model, use(SOL[0], base), use(SOL[1], candidate)]
    both = present(getattr(report(tmp_path / "both", *agreeing, configs=BOTH_MODELS), measure))
    assert (both.questions, both.pairs, both.base) == pytest.approx((4, 8, 0.25))
    assert alone.typical.ci95[0] < alone.typical.ci95[1] and alone.total.ci95[0] < alone.total.ci95[1]
    assert both.typical.ci95 == pytest.approx(alone.typical.ci95)
    assert both.total.ci95 == pytest.approx(alone.total.ci95)

    one_question = [use(BASE, {"q1": 0.10}), use(CANDIDATE, {"q1": 0.10})]
    differing = [*one_question, use(SOL[0], {"q1": 0.30}), use(SOL[1], {"q1": 0.50})]
    point = present(getattr(report(tmp_path / "point", *differing, configs=BOTH_MODELS), measure))
    assert (point.questions, point.pairs) == (1, 2)
    assert point.total.ci95 == pytest.approx((0.5, 0.5))
    assert point.typical.ci95 == pytest.approx((0.290994, 0.290994), abs=1e-6)


@pytest.mark.parametrize(("measure", "use"), [("cost", spent), ("time", took)])
@pytest.mark.parametrize(("stage", "questions", "total"), [("pilot", 2, 0.5), ("half", 3, 1.0)])
def test_cost_and_time_cover_only_the_stages_questions_and_the_agent_configs_asked_for(
    tmp_path: Path, measure: str, use: Use, stage: str, questions: int, total: float
) -> None:
    parts = [
        use(BASE, {"p1": 1.0, "q1": 0.10, "q2": 0.30, "q3": 0.60}),
        use(CANDIDATE, {"p1": 9.0, "q1": 0.10, "q2": 0.50, "q3": 1.40}),
        use(SOL[0], {"q1": 1.0, "q2": 1.0, "q3": 1.0}),
        use(SOL[1], {"q1": 7.0, "q2": 7.0, "q3": 7.0}),
    ]
    made = report(
        tmp_path,
        *parts,
        configs=BOTH_MODELS,
        prompts=[prompt("p1", split="pick"), prompt("q1"), prompt("q2"), prompt("q3")],
        stage=stage,
        config_hashes=[agent_config_hash(BASE), agent_config_hash(CANDIDATE)],
    )
    change = present(getattr(made, measure))
    assert (change.questions, change.pairs) == (questions, questions)
    assert change.total.change == pytest.approx(total)


def test_a_report_written_before_cost_and_time_loads_without_them(tmp_path: Path) -> None:
    made = report(tmp_path, answers(BASE), answers(CANDIDATE))
    assert made.cost is not None and made.time is not None
    assert ValidationReport.model_validate_json(made.model_dump_json()) == made
    earlier = json.loads(made.model_dump_json())
    del earlier["cost"], earlier["time"]
    loaded = ValidationReport.model_validate_json(json.dumps(earlier))
    assert (loaded.cost, loaded.time) == (None, None)
