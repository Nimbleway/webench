"""A model or a kind of question whose cost can't be compared, because a lost answer in it has nothing to be assumed
from or a web call in it has no known price: the cost limit leaves it out, and one note names it and says why."""

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from tests.fixtures import agent_response, model_turn, prompt, web_call
from tests.test_validation_late_cost import GPT, LATE, SONNET, Costs, Sides, costing, late, reported, sides
from tests.test_validation_late_cost_limits import naming, on_cost, shown_past
from tests.test_validation_report import Part
from webench.models import AgentConfig, Tool
from webench.validation.gate import gate
from webench.validation.limits import LimitResult, check_limits
from webench.validation.report import ValidationReport
from webench.validation.thresholds import Thresholds

KINDS: Mapping[str, Tool] = {"q": "research", "s": "search", "e": "extract", "b": "browse"}
GROUPS = (SONNET, GPT, *KINDS.values())
NO_BOUNDS, NO_PRICE = "other answer", "no known price"
Answered = Mapping[str, tuple[Costs, Costs]]  # by the letter of a kind of question: the base's costs, the candidate's
HALF_THE_PRICE: tuple[Costs, Costs] = ([0.10] * 8, [0.05] * 8)


def answers_of(configs: Sides, answered: Answered) -> list[Part]:
    return [
        costing(config, dollars, kind)
        for kind, both in answered.items()
        for config, dollars in zip(configs, both, strict=True)
    ]


def made_of(tmp_path: Path, models: Sequence[tuple[Sides, Answered]], *more: Part) -> ValidationReport:
    """A report on those models, each asked the same number of questions of a kind."""
    asked = {kind: len(base) for _, answered in models for kind, (base, _) in answered.items()}
    parts = [part for configs, answered in models for part in answers_of(configs, answered)]
    return reported(
        tmp_path,
        [config for configs, _ in models for config in configs],
        [prompt(f"{kind}{number}", KINDS[kind]) for kind, n in asked.items() for number in range(1, n + 1)],
        *parts,
        *more,
    )


def groups_in(text: str) -> list[str]:
    """The groups a text names: whole words, since "research" holds "search"."""
    return [name for name in GROUPS if re.search(rf"\b{re.escape(name)}\b", text)]


def left_out(result: LimitResult, why: str) -> list[str]:
    """The groups the notes say were left out for that reason, one for each note that does."""
    named = [groups_in(note) for note in naming(why, result.notes) if not shown_past([note])]
    assert [len(names) for names in named] == [1] * len(named)
    return sorted(name for names in named for name in names)


def unpriced(config: AgentConfig, question: str) -> Part:
    return [agent_response(question, config, steps=[model_turn(0.05), web_call(cost=None)])], []


@pytest.mark.parametrize(
    ("whole", "verdict"),
    [
        pytest.param(HALF_THE_PRICE, "passed", id="passed"),
        pytest.param(([0.10] * 8, [0.30] * 8), "failed", id="failed"),
        pytest.param(([0.10] * 8, [0.05, 0.30] * 4), "not_shown", id="not shown"),
    ],
)
@pytest.mark.parametrize(
    ("base", "candidate"),
    [
        pytest.param([0.10], [LATE], id="its only answer"),
        pytest.param([0.10] * 5, [LATE] * 5, id="all of the candidate's"),
        pytest.param([LATE] * 5, [0.10] * 5, id="all of the base's"),
        pytest.param([0.10] * 5, [LATE, 0.0, 0.0, 0.0, LATE], id="all but some that cost nothing"),
    ],
)
def test_a_kind_of_question_whose_lost_answer_has_no_bounds_is_named_and_the_verdict_stays_the_wholes(
    tmp_path: Path, base: Costs, candidate: Costs, whole: tuple[Costs, Costs], verdict: str
) -> None:
    result = on_cost(made_of(tmp_path, [(sides(0.10), {"q": whole, "s": (base, candidate)})]))
    assert result.verdict == verdict
    assert (left_out(result, NO_BOUNDS), left_out(result, NO_PRICE)) == (["search"], [])
    assert "search" not in groups_in(" ".join(result.reasons))


def test_a_kind_of_question_left_out_for_one_model_is_named_though_the_others_are_three_times_as_dear(
    tmp_path: Path,
) -> None:
    """None of the first model's search answers came. The second's would fail the limit if they were compared alone."""
    first: Answered = {"q": ([1.00] * 40, [0.50] * 40), "s": ([0.10] * 8, [LATE] * 8)}
    second: Answered = {"q": ([1.00] * 40, [0.50] * 40), "s": ([0.10] * 8, [0.30] * 8)}
    result = on_cost(made_of(tmp_path, [(sides(0.50), first), (sides(0.50, GPT), second)]))
    assert (result.verdict, result.reasons) == ("passed", [])
    assert left_out(result, NO_BOUNDS) == ["search"]


@pytest.mark.parametrize("side", [0, 1], ids=["base", "candidate"])
def test_a_model_whose_lost_answers_have_no_bounds_is_named(tmp_path: Path, side: int) -> None:
    """The kind of question the lost answers are of has no bounds either: a note each."""
    silent: tuple[Costs, Costs] = ([LATE] * 8, [0.10] * 8) if side == 0 else ([0.10] * 8, [LATE] * 8)
    result = on_cost(made_of(tmp_path, [(sides(0.50), {"q": HALF_THE_PRICE}), (sides(0.50, GPT), {"q": silent})]))
    assert result.verdict == "not_shown"
    assert left_out(result, NO_BOUNDS) == [GPT, "research"]


def test_the_groups_are_named_when_nothing_at_all_could_be_compared(tmp_path: Path) -> None:
    result = on_cost(made_of(tmp_path, [(sides(0.50), {"q": ([0.10] * 4, [LATE] * 4)})]))
    assert (result.verdict, result.change) == ("not_shown", None)
    assert left_out(result, NO_BOUNDS) == [SONNET, "research"]


@pytest.mark.parametrize("dollars", [0.05, 0.30], ids=["half the price", "three times as dear"])
def test_a_model_and_a_kind_of_question_with_an_unpriced_web_call_are_named(tmp_path: Path, dollars: float) -> None:
    first, second = sides(0.50), sides(0.50, GPT)
    fine: Answered = {"q": HALF_THE_PRICE, "s": HALF_THE_PRICE}
    with_unpriced: Answered = {"q": HALF_THE_PRICE, "s": ([0.10] * 8, [dollars] * 7)}
    made = made_of(tmp_path, [(first, fine), (second, with_unpriced)], unpriced(second[1], "s8"))
    result = on_cost(made)
    assert result.verdict == "not_shown"
    assert (left_out(result, NO_PRICE), left_out(result, NO_BOUNDS)) == ([GPT, "search"], [])


def test_every_group_left_out_has_a_note_of_its_own_with_its_own_reason(tmp_path: Path) -> None:
    """Search and extract have a lost answer with no bounds, browse a web call with no price. The model has that call
    too."""
    configs = sides(0.50)
    answered: Answered = {
        "q": HALF_THE_PRICE,
        "s": ([0.10] * 4, [LATE] * 4),
        "e": ([LATE] * 4, [0.10] * 4),
        "b": ([0.10] * 4, [0.05] * 3),
    }
    result = on_cost(made_of(tmp_path, [(configs, answered)], unpriced(configs[1], "b4")))
    assert left_out(result, NO_BOUNDS) == ["extract", "search"]
    assert left_out(result, NO_PRICE) == ["browse", SONNET]


def test_a_group_with_both_an_unpriced_web_call_and_a_lost_answer_has_one_note(tmp_path: Path) -> None:
    configs = sides(0.50)
    answered: Answered = {"q": HALF_THE_PRICE, "s": ([0.10] * 4, [0.05] * 2)}
    more = unpriced(configs[1], "s3"), late(configs[1], "s4")
    result = on_cost(made_of(tmp_path, [(configs, answered)], *more))
    assert [groups_in(note) for note in result.notes].count(["search"]) == 1
    assert left_out(result, NO_PRICE) == [SONNET, "search"]


def test_a_group_whose_lost_answer_has_bounds_isnt_named(tmp_path: Path) -> None:
    answered: Answered = {"q": HALF_THE_PRICE, "s": ([0.10] * 4, [LATE, 0.05, 0.05, 0.05])}
    result = on_cost(made_of(tmp_path, [(sides(0.05), answered)]))
    assert result.verdict == "passed"
    assert groups_in(" ".join(result.notes)) == []


def test_the_gate_notes_a_group_left_out_of_the_cost_limit_once_and_of_no_other(tmp_path: Path) -> None:
    made = made_of(tmp_path, [(sides(0.10), {"q": HALF_THE_PRICE, "s": ([0.10] * 4, [LATE] * 4)})])
    limits = Thresholds(max_cost_rise=0.12, max_time_rise=5000.0, min_questions=3, min_group_questions=4)
    cost, time = check_limits(made, limits)
    assert (left_out(cost, NO_BOUNDS), left_out(time, NO_BOUNDS)) == (["search"], [])
    assert len(naming(NO_BOUNDS, gate(made, limits).notes)) == 1
    assert groups_in(" ".join(gate(made, Thresholds(max_time_rise=5000.0)).notes)) == []
