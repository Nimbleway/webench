"""What a lost answer may have cost at the least: what the model's cheapest other answer on that side did, of those that
cost anything. An answer that cost nothing (a request refused on its first turn) says nothing of what one costs."""

from collections.abc import Sequence
from pathlib import Path

import pytest

from tests.fixtures import agent_response, model_turn
from tests.test_validation_changes import present
from tests.test_validation_late_cost import (
    GPT,
    LATE,
    Costs,
    assumed_range,
    comparisons,
    costing,
    late,
    questions,
    reported,
    sides,
    sums,
)
from tests.test_validation_late_cost_limits import UNPRICED, naming, on_cost, one_model
from tests.test_validation_limits_groups import numbers
from tests.test_validation_report import Part
from webench.models import AgentConfig, ResponseStatus, Step
from webench.validation.report import ValidationReport

FREE = 0.0
FREE_ANSWERS: dict[str, tuple[ResponseStatus, list[Step]]] = {
    "refused on its first turn": ("vendor_error", [model_turn(FREE)]),
    "failed before any turn": ("vendor_error", []),
    "answered for nothing": ("ok", [model_turn(FREE)]),
}


def refused(config: AgentConfig, question: str, *tries: float) -> Part:
    """An answer whose last try was refused, each of its ``tries`` at that cost."""
    *thrown_away, last = tries
    made = [agent_response(question, config, steps=[model_turn(usd)], status="our_error") for usd in thrown_away]
    return [*made, agent_response(question, config, steps=[model_turn(last)], status="vendor_error")], []


@pytest.mark.parametrize(
    ("side", "favourable", "unfavourable"),
    [
        pytest.param(0, (0.90, 0.70, -0.292893), (0.20, 0.70, 1.0), id="base"),
        pytest.param(1, (0.70, 0.20, -0.5), (0.70, 0.90, 0.414214), id="candidate"),
    ],
)
@pytest.mark.parametrize("free", FREE_ANSWERS)
def test_an_answer_that_cost_nothing_sets_no_lower_end(
    tmp_path: Path,
    free: str,
    side: int,
    favourable: tuple[float, float, float],
    unfavourable: tuple[float, float, float],
) -> None:
    """Each comparison is given as what the base's and the candidate's answers cost in all, and the typical change."""
    configs = sides(0.80)
    status, steps = FREE_ANSWERS[free]
    parts = [
        costing(configs[1 - side], (0.10, 0.20, 0.40)),
        costing(configs[side], (0.10,)),
        ([agent_response("q2", configs[side], steps=steps, status=status)], []),
        late(configs[side], "q3"),
    ]
    made = reported(tmp_path, configs, questions(3), *parts)
    assert assumed_range(made.cost) == pytest.approx((1, 0.10, 0.80))
    best, worst = comparisons(made.cost)
    assert (*sums(best), best.typical.change) == pytest.approx(favourable, abs=1e-6)
    assert (*sums(worst), worst.typical.change) == pytest.approx(unfavourable, abs=1e-6)
    assert [(found.pairs, found.typical_pairs) for found in (best, worst)] == [(3, 2)] * 2


@pytest.mark.parametrize(
    ("tries", "least"),
    [
        pytest.param((0.02,), 0.02, id="it cost something"),
        pytest.param((0.05, FREE), 0.05, id="only its last try cost nothing"),
    ],
)
def test_a_refused_answer_that_was_paid_for_still_sets_the_lower_end(
    tmp_path: Path, tries: Sequence[float], least: float
) -> None:
    configs = base, candidate = sides(0.80)
    parts = costing(base, (0.10, 0.20, 0.40)), costing(candidate, (0.10,)), refused(candidate, "q2", *tries)
    made = reported(tmp_path, configs, questions(3), *parts, late(candidate, "q3"))
    assert assumed_range(made.cost) == pytest.approx((1, least, 0.80))


def beside_a_known_model(tmp_path: Path, side: int, costs: Costs) -> ValidationReport:
    """Two models on the same questions, all at ten cents but for the second one's answers on that side."""
    known, silent = sides(0.50), sides(0.50, GPT)
    others = [costing(config, [0.10] * len(costs)) for config in (*known, silent[1 - side])]
    return reported(tmp_path, (*known, *silent), questions(len(costs)), *others, costing(silent[side], costs))


@pytest.mark.parametrize("side", [0, 1], ids=["base", "candidate"])
def test_a_lost_answer_beside_only_answers_that_cost_nothing_has_no_bounds(tmp_path: Path, side: int) -> None:
    made = beside_a_known_model(tmp_path, side, [FREE, FREE, *[LATE] * 3, FREE, FREE, FREE])
    cost = present(made.cost)
    assert (cost.assumed, cost.without_bounds) == (None, 3)
    result = on_cost(made)
    assert result.verdict == "not_shown"
    assert naming("other answer", result.reasons) and not naming(UNPRICED, result.reasons)


@pytest.mark.parametrize("side", [0, 1], ids=["base", "candidate"])
def test_every_lost_answer_without_bounds_is_counted_not_every_agent_config(tmp_path: Path, side: int) -> None:
    cost = present(beside_a_known_model(tmp_path, side, [LATE] * 5).cost)
    assert (cost.assumed, cost.without_bounds) == (None, 5)


def test_the_lost_turns_are_still_counted_as_unpriced_when_a_cost_is_assumed(tmp_path: Path) -> None:
    cost = present(one_model(tmp_path, 0.50, [0.10, 0.10, 0.10, LATE], [0.10, LATE, LATE, 0.10]).cost)
    assert assumed_range(cost)[0] == 3
    assert (cost.unpriced_steps, cost.without_bounds) == (3, 0)


# --- what the limit makes of it ---------------------------------------------------------------------------------------


def test_a_refused_answer_beside_a_lost_one_never_fails_a_candidate_that_may_be_within_the_limit(
    tmp_path: Path,
) -> None:
    """The four answers that came cost 15% more than their base's. The lost one's base cost a dollar, so if it cost what
    they did, the least it can have, it was far cheaper than its base."""
    base = [*[0.10] * 5, 1.00]
    result = on_cost(one_model(tmp_path, 0.50, base, [*[0.115] * 4, FREE, LATE]))
    assert result.verdict == "not_shown"
    (note,) = naming("assumed between", result.notes)
    assert numbers(note) >= {0.115, 0.5} and FREE not in numbers(note)


def test_a_refused_answer_beside_a_lost_one_never_passes_a_candidate_that_may_be_past_the_limit(tmp_path: Path) -> None:
    """The base's cheapest answer cost a cent. If its lost one did too, the candidate's was ten times as dear."""
    base, candidate = [*[0.10] * 17, 0.01, FREE, LATE], [*[0.10] * 17, 0.01, 0.10, 0.10]
    result = on_cost(one_model(tmp_path, 0.10, base, candidate))
    assert result.verdict == "not_shown"
    (note,) = naming("assumed between", result.notes)
    assert numbers(note) >= {0.01, 0.1} and FREE not in numbers(note)


@pytest.mark.parametrize(("min_questions", "verdict"), [(8, "passed"), (9, "not_shown")])
def test_too_few_questions_keep_a_pass_away_when_a_cost_is_assumed_too(
    tmp_path: Path, min_questions: int, verdict: str
) -> None:
    made = one_model(tmp_path, 0.05, [0.10] * 8, [LATE, *[0.10] * 7])
    assert assumed_range(made.cost)[0] == 1
    result = on_cost(made, min_questions=min_questions)
    assert result.verdict == verdict
    assert bool(naming("too few questions (8", result.reasons)) == (verdict == "not_shown")
