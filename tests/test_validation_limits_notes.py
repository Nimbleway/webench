"""Which model or kind of question past a release limit is noted as not counted, whatever the limit's verdict, and
which never is."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.test_validation_lift import ARMS, three_arms
from tests.test_validation_limits import MEASURES, SONNET, Measure, change, compared, group
from tests.test_validation_limits_groups import held, past, within
from tests.test_validation_report import report
from webench.validation.report import ValidationReport


def test_a_group_past_the_quality_limit_on_an_unrecorded_number_of_questions_neither_fails_nor_is_noted(
    tmp_path: Path,
) -> None:
    result = held(compared(tmp_path, groups=[group(**past("quality", None))]), "quality")
    assert (result.verdict, result.reasons, result.notes) == ("passed", [], [])


def differences(stored: dict[str, Any]) -> list[dict[str, Any]]:
    """Every difference of a report with one model and an alone arm."""
    (model,) = stored["models"]
    lifts = [*stored["pooled_lift"].values(), *model["lift"].values()]
    return [stored["pooled"], model["diff"], *(part["quality"] for part in stored["groups"]), *lifts]


def test_a_stored_report_whose_differences_have_no_questions_loads_with_none_recorded(tmp_path: Path) -> None:
    stored = json.loads(report(tmp_path, *three_arms(), configs=ARMS, stage="full").model_dump_json())
    for difference in differences(stored):
        del difference["questions"]
    loaded = ValidationReport.model_validate_json(json.dumps(stored))
    # pooled, the model's, its group and the two kinds of question's, then the four lifts
    assert [difference["questions"] for difference in differences(loaded.model_dump())] == [None] * 9


@pytest.mark.parametrize("whole", [within, past], ids=["the whole within the limit", "the whole past it"])
def test_a_small_group_past_the_cost_limit_is_noted_when_the_whole_cost_has_an_unpriced_step(
    tmp_path: Path, whole: Callable[[Measure, int], dict[str, Any]]
) -> None:
    cost = whole("cost", 200)["cost"].model_copy(update={"unpriced_steps": 1})
    result = held(compared(tmp_path, cost=cost, groups=[group(**past("cost", 19))]), "cost")
    assert result.verdict == "not_shown"
    assert [SONNET in note for note in result.notes] == [True]


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize(
    ("whole", "verdict"),
    [
        pytest.param(past, "not_shown", id="the whole past the limit"),
        pytest.param(within, "passed", id="the whole within it"),
    ],
)
def test_a_small_group_past_the_limit_is_noted_when_the_whole_has_too_few_compared_questions(
    tmp_path: Path, measure: Measure, whole: Callable[[Measure, int], dict[str, Any]], verdict: str
) -> None:
    small = group("research", "tool", **past(measure, 7))
    result = held(compared(tmp_path, groups=[small], **whole(measure, 19)), measure)
    assert result.verdict == verdict
    assert ["research" in note for note in result.notes] == [True]


@pytest.mark.parametrize("questions", [19, 1])
@pytest.mark.parametrize(("unpriced_in_whole", "verdict"), [(0, "passed"), (1, "not_shown")])
def test_a_small_group_past_the_cost_limit_with_an_unpriced_step_is_noted_only_for_its_unknown_price(
    tmp_path: Path, questions: int, unpriced_in_whole: int, verdict: str
) -> None:
    unpriced = group(cost=change(0.11, 0.3, unpriced_steps=1, questions=questions))
    whole = change(-0.01, 0.01, unpriced_steps=unpriced_in_whole)
    result = held(compared(tmp_path, cost=whole, groups=[unpriced]), "cost")
    assert result.verdict == verdict
    (note,) = result.notes
    assert SONNET in note and "no known price" in note and "past the limit" not in note
