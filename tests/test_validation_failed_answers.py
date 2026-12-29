"""How a validation report counts answers that failed, and what its gate makes of a difference of zero or nearly so."""

from pathlib import Path

import pytest

from tests.fixtures import prompt
from tests.test_validation_changes import BOTH_MODELS, MODELS, Use, changes, present, spent, took
from tests.test_validation_lift import ALONE, ARMS, alone
from tests.test_validation_report import BASE, CANDIDATE, SOL, Part, answers, failed, report
from webench.models import AgentConfig, ResponseStatus
from webench.stats import PairedDiff
from webench.validation.gate import gate
from webench.validation.thresholds import Thresholds

SIDES = pytest.mark.parametrize(("config", "other"), [(CANDIDATE, BASE), (BASE, CANDIDATE)], ids=["candidate", "base"])
STAGES = pytest.mark.parametrize("stage", ["half", "full"])


def quality(diff: PairedDiff | None) -> tuple[int, float]:
    assert diff is not None
    return diff.n, diff.mean_diff


def scored(config: AgentConfig, scores: dict[str, float]) -> list[Part]:
    return [answers(config, score, question) for question, score in scores.items()]


@pytest.mark.parametrize(
    ("base_answered", "candidate_answered", "mean_diff"),
    [
        pytest.param("q1 q2 q3 q4", "q1 q2 q3", -0.125, id="candidate"),
        pytest.param("q1 q2 q3", "q1 q2 q3 q4", 0.125, id="base"),
        pytest.param("q1 q2 q3", "q1 q2 q3", 0.0, id="both sides on one question"),
        pytest.param("q1 q2 q3 q4", "", -0.5, id="candidate on every question"),
    ],
)
def test_a_failed_answer_counts_as_0_in_a_models_quality_and_the_pooled_quality(
    tmp_path: Path, base_answered: str, candidate_answered: str, mean_diff: float
) -> None:
    parts = [failed(CANDIDATE, "q1", "vendor_error")]  # where q1 is answered below, this was its first try
    for config, answered in ((BASE, base_answered), (CANDIDATE, candidate_answered)):
        parts.append(answers(config, 5.0, answered))
        parts += [failed(config, q, "vendor_error") for q in ("q1", "q2", "q3", "q4") if q not in answered]
    made = report(tmp_path, *parts)
    assert quality(made.models[0].diff) == pytest.approx((4, mean_diff))
    assert quality(made.pooled) == pytest.approx((4, mean_diff))


@SIDES
@pytest.mark.parametrize("trouble", ["unjudged", "our_error", "missing"])
@pytest.mark.parametrize("other_side", ["ok", "vendor_error"])
def test_an_unjudged_lost_or_missing_answer_leaves_its_question_out_of_quality(
    tmp_path: Path, config: AgentConfig, other: AgentConfig, trouble: str, other_side: str
) -> None:
    parts = [answers(config, 5.0, "q1 q2 q3"), answers(other, 5.0, "q1 q2 q3")]
    parts.append(answers(other, 5.0, "q4") if other_side == "ok" else failed(other, "q4", "vendor_error"))
    if trouble == "unjudged":
        parts.append(answers(config, None, "q4"))
    elif trouble == "our_error":
        parts.append(failed(config, "q4", "our_error"))
    made = report(tmp_path, *parts)
    assert quality(made.models[0].diff) == pytest.approx((3, 0.0))
    assert quality(made.pooled) == pytest.approx((3, 0.0))


@pytest.mark.parametrize(
    ("failing", "candidate_answered", "alone_answered", "candidate_lift", "base_lift"),
    [
        pytest.param(CANDIDATE, "q1 q2 q3", "q1 q2 q3 q4", 0.1, 0.2, id="candidate"),
        pytest.param(ALONE, "q1 q2 q3 q4", "q1 q2 q3", 0.425, 0.325, id="alone"),
    ],
)
def test_a_failed_answer_counts_as_0_in_the_pooled_lift_over_alone(
    tmp_path: Path,
    failing: AgentConfig,
    candidate_answered: str,
    alone_answered: str,
    candidate_lift: float,
    base_lift: float,
) -> None:
    arms = [answers(BASE, 7.0), answers(CANDIDATE, 8.0, candidate_answered), alone(5.0, alone_answered)]
    made = report(tmp_path, *arms, failed(failing, "q4", "vendor_error"), configs=ARMS)
    assert made.pooled_lift is not None
    assert quality(made.pooled_lift.candidate) == pytest.approx((4, candidate_lift))
    assert quality(made.pooled_lift.base) == pytest.approx((4, base_lift))


@pytest.mark.parametrize(
    ("base", "candidate", "means", "expected"),
    [
        pytest.param((10.0, "ok"), (90.0, "vendor_error"), (10.0, 50.0), (4.0, 2.0), id="candidate"),
        pytest.param((90.0, "vendor_error"), (10.0, "ok"), (50.0, 10.0), (-0.8, -0.666667), id="base"),
        pytest.param((30.0, "vendor_error"), (90.0, "vendor_error"), (20.0, 50.0), (1.5, 0.732051), id="both sides"),
        pytest.param((10.0, "ok"), (0.0, "vendor_error"), (10.0, 5.0), (-0.5, 0.0), id="candidate at once"),
    ],
)
def test_a_failed_answers_seconds_count_in_total_and_typical_time(
    tmp_path: Path,
    base: tuple[float, ResponseStatus],
    candidate: tuple[float, ResponseStatus],
    means: tuple[float, float],
    expected: tuple[float, float],
) -> None:
    answered = [took(BASE, {"q1": 10.0}), took(CANDIDATE, {"q1": 10.0})]
    second = [took(config, {"q2": s}, status) for config, (s, status) in ((BASE, base), (CANDIDATE, candidate))]
    time = present(report(tmp_path, *answered, *second).time)
    assert (time.questions, time.pairs) == (2, 2)
    assert (time.base, time.candidate) == pytest.approx(means)
    assert changes(time) == pytest.approx(expected, abs=1e-6)


@SIDES
@pytest.mark.parametrize("status", ["our_error", None], ids=["our_error", "missing"])
@pytest.mark.parametrize("other_status", ["ok", "vendor_error"])
def test_a_lost_or_missing_answer_leaves_its_pair_out_of_time_even_when_the_other_side_failed(
    tmp_path: Path, config: AgentConfig, other: AgentConfig, status: ResponseStatus | None, other_status: ResponseStatus
) -> None:
    parts = [took(BASE, {"q1": 10.0}), took(CANDIDATE, {"q1": 20.0}), took(other, {"q2": 40.0}, other_status)]
    if status is not None:
        parts.append(took(config, {"q2": 90.0}, status))
    time = present(report(tmp_path, *parts).time)
    assert (time.questions, time.pairs) == (1, 1)
    assert (time.base, time.candidate) == pytest.approx((10.0, 20.0))
    assert changes(time) == pytest.approx((1.0, 1.0))


@pytest.mark.parametrize(("measure", "use"), [("cost", spent), ("time", took)])
@pytest.mark.parametrize(
    ("base", "candidate", "one_model", "two_models", "total"),
    [
        pytest.param((0.10, 0.10), (0.20, 0.0), (2, 1), (4, 2), 0.0, id="the candidate used nothing on q2"),
        pytest.param((0.10, 0.0), (0.20, 0.10), (2, 1), (4, 2), 2.0, id="the base used nothing on q2"),
        pytest.param((0.10, 0.0), (0.20, 0.0), (2, 1), (4, 2), 1.0, id="neither used anything on q2"),
        pytest.param((0.10, 0.10), (0.20, 0.20), (2, 2), (4, 4), 1.0, id="both used something on both"),
    ],
)
def test_typical_pairs_counts_only_the_pairs_above_0_on_both_sides(
    tmp_path: Path,
    measure: str,
    use: Use,
    base: tuple[float, float],
    candidate: tuple[float, float],
    one_model: tuple[int, int],
    two_models: tuple[int, int],
    total: float,
) -> None:
    before, after = dict(zip(("q1", "q2"), base, strict=True)), dict(zip(("q1", "q2"), candidate, strict=True))
    parts = [use(BASE, before), use(CANDIDATE, after)]
    one = present(getattr(report(tmp_path / "one", *parts), measure))
    parts += [use(SOL[0], before), use(SOL[1], after)]
    two = present(getattr(report(tmp_path / "two", *parts, configs=BOTH_MODELS), measure))
    assert (one.pairs, one.typical_pairs) == one_model
    assert (two.pairs, two.typical_pairs) == two_models
    assert changes(one) == pytest.approx((total, 1.0))


@STAGES
@pytest.mark.parametrize(
    ("base", "candidates"),
    [
        pytest.param(5.0, [(7.0, 7.0), (3.0, 3.0)], id="a hair below 0"),
        pytest.param(4.0, [(7.0, 7.0), (1.0, 1.0)], id="two hairs below 0"),
        pytest.param(6.0, [(8.0, 8.0), (4.0, 4.0)], id="a hair above 0"),
        pytest.param(5.0, [(7.0, 3.0), (3.0, 1.0)], id="q1 cancels and q2 is worse"),
        pytest.param(5.0, [(6.0, 6.0), (7.0, 7.0), (2.0, 2.0)], id="three models"),
    ],
)
def test_an_interval_off_0_only_by_float_noise_is_not_significant_and_passes_the_gate(
    tmp_path: Path, stage: str, base: float, candidates: list[tuple[float, float]]
) -> None:
    parts: list[Part] = []
    for (theirs, ours), (q1, q2) in zip(MODELS, candidates, strict=False):
        parts += [answers(theirs, base, "q1 q2"), *scored(ours, {"q1": q1, "q2": q2})]
    configs = tuple(config for sides in MODELS[: len(candidates)] for config in sides)
    made = report(tmp_path, *parts, configs=configs, prompts=[prompt("q1"), prompt("q2")], stage=stage)
    assert made.pooled is not None and made.pooled.n == 2 * len(candidates)
    assert not made.pooled.significant
    assert gate(made, Thresholds()).failures == []


@STAGES
@pytest.mark.parametrize(
    ("scores", "ci95"),
    [
        pytest.param({"q1": 4.99, "q2": 4.96}, (-0.004, -0.001), id="tenths of a point"),
        pytest.param({"q1": 4.99999, "q2": 4.99996}, (-0.000004, -0.000001), id="too small to print"),
    ],
)
def test_a_small_but_real_regression_is_significant_and_fails_the_gate(
    tmp_path: Path, stage: str, scores: dict[str, float], ci95: tuple[float, float]
) -> None:
    parts = [answers(BASE, 5.0, "q1 q2"), *scored(CANDIDATE, scores)]
    made = report(tmp_path, *parts, prompts=[prompt("q1"), prompt("q2")], stage=stage)
    assert made.pooled is not None and made.pooled.ci95 == pytest.approx(ci95)
    assert made.pooled.significant
    (failure,) = gate(made, Thresholds()).failures
    assert failure.startswith(f"{stage}: ") and failure.endswith("wholly below 0")
