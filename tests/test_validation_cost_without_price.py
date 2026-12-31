"""A model or a kind of question in which no pair of answers has a cost on both sides, because a web call in it has no
known price: the cost limit leaves it out, and one note names the missing price."""

from collections.abc import Callable
from pathlib import Path

import pytest

from tests.fixtures import agent_response, model_turn, web_call
from tests.test_validation_late_cost import GPT, late, sides
from tests.test_validation_late_cost_left_out import HALF_THE_PRICE, NO_BOUNDS, NO_PRICE, groups_in, left_out, made_of
from tests.test_validation_late_cost_limits import on_cost
from tests.test_validation_report import Part
from webench.models import AgentConfig


def only_a_call_with_no_price(config: AgentConfig, question: str) -> Part:
    return [agent_response(question, config, steps=[model_turn(0.0), web_call(cost=None)])], []


@pytest.mark.parametrize("second", [only_a_call_with_no_price, late], ids=["alone", "beside one that never came"])
def test_a_model_and_a_kind_of_question_with_nothing_to_compare_and_an_unpriced_call_have_one_note_each(
    tmp_path: Path, second: Callable[[AgentConfig, str], Part]
) -> None:
    configs = sides(0.50, GPT)
    made = made_of(
        tmp_path,
        [(sides(0.50), {"q": HALF_THE_PRICE}), (configs, {"s": ([0.10] * 2, [])})],
        only_a_call_with_no_price(configs[1], "s1"),
        second(configs[1], "s2"),
    )
    assert {group.name for group in made.groups if group.cost is None} == {GPT, "search"}

    result = on_cost(made)
    assert (left_out(result, NO_PRICE), left_out(result, NO_BOUNDS)) == ([GPT, "search"], [])
    assert sorted(name for note in result.notes for name in groups_in(note)) == [GPT, "search"]
