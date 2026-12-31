"""One model or one kind of question that got slower or dearer in sum is noted and decides nothing, and it fails a limit
by its typical answer only with enough pairs of answers behind that number."""

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.test_validation_gate_limits import STAGES, named
from tests.test_validation_limits import MEASURES, SONNET, Measure, change, compared, diff, group
from tests.test_validation_limits_groups import LIMITS, NAMES, SOL_NAME, SPENT, held, naming
from webench.validation.changes import Change
from webench.validation.gate import gate
from webench.validation.limits import LimitResult, check_limits
from webench.validation.report import Group, ValidationReport
from webench.validation.thresholds import Thresholds

Range = tuple[float, float]
WITHIN, PAST = (-0.02, 0.09), (0.12, 0.30)  # a typical answer's range, against a limit of 0.1
SUM_WITHIN, SUM_PAST = (0.01, (-0.04, 0.06)), (0.45, (0.12, 0.80))  # a total's change and its range
OTHER: dict[Measure, Measure] = {"cost": "time", "time": "cost"}

spent = pytest.mark.parametrize("measure", SPENT)
groups_of_each_kind = pytest.mark.parametrize(("name", "kind"), [(SONNET, "model"), ("research", "tool")])


def rise(
    typical: Range,
    total: tuple[float, Range],
    *,
    questions: int = 20,
    pairs: int = 20,
    typical_pairs: int | None = None,
) -> Change:
    """A change in cost or time; every pair has the measure on both sides unless ``typical_pairs`` says how many do."""
    made = change(*typical, total=total[0], total_range=total[1], questions=questions)
    return made.model_copy(update={"pairs": pairs, "typical_pairs": pairs if typical_pairs is None else typical_pairs})


def dearer_in_sum(name: str, kind: str, measure: Measure, total: tuple[float, Range] = SUM_PAST) -> Group:
    """A group whose typical answer is within the limit, from a stage with 60 questions of its kind."""
    return group(name, kind, 60, **{measure: rise(WITHIN, total)})


def thresholds(**settings: Any) -> Thresholds:
    return Thresholds.model_validate({**LIMITS, **settings})


def gives(text: str, number: str) -> bool:
    """Whether ``text`` has ``number`` as written: 45.0 isn't in 145.0 nor in 45.01."""
    return re.search(rf"(?<![\d.]){re.escape(number)}(?!\d)", text) is not None


def notes_naming(name: str, result: LimitResult) -> list[str]:
    return [note for note in result.notes if name in note]


@spent
@groups_of_each_kind
@pytest.mark.parametrize(
    ("total", "limit", "numbers"),
    [
        pytest.param((0.45, (0.12, 0.80)), 0.10, ("45.0", "12.0", "80.0", "10.0%"), id="45% more"),
        pytest.param((0.236, (0.151, 1.617)), 0.15, ("23.6", "15.1", "161.7", "15.0%"), id="23.6% more"),
    ],
)
def test_a_groups_total_wholly_past_the_limit_is_noted_with_its_name_measure_change_range_and_the_limit(
    tmp_path: Path,
    measure: Measure,
    name: str,
    kind: str,
    total: tuple[float, Range],
    limit: float,
    numbers: tuple[str, ...],
) -> None:
    groups = [group(SOL_NAME, "model", 60), dearer_in_sum(name, kind, measure, total), group("browse", "tool", 60)]
    results = check_limits(compared(tmp_path, groups=groups), thresholds(**{f"max_{measure}_rise": limit}))
    assert [(found.measure, len(found.notes)) for found in results] == [(m, int(m == measure)) for m in MEASURES]
    (note,) = [note for found in results for note in found.notes]
    assert (naming(NAMES, [note]), named([note])) == ({name}, {measure})
    assert [number for number in numbers if not gives(note, number)] == [] and "\n" not in note
    assert [(found.verdict, found.reasons) for found in results] == [("passed", [])] * 3


def nothing(measure: Measure) -> dict[str, Any]:
    return {}


def this_not_shown(measure: Measure) -> dict[str, Any]:
    return {measure: rise((-0.01, 0.3), SUM_WITHIN, questions=200, pairs=400)}


def other_not_shown(measure: Measure) -> dict[str, Any]:
    return this_not_shown(OTHER[measure])


def other_failed(measure: Measure) -> dict[str, Any]:
    return {OTHER[measure]: rise(PAST, SUM_WITHIN, questions=200, pairs=400)}


def quality_failed(measure: Measure) -> dict[str, Any]:
    return {"quality": diff(-0.08, -0.03)}


def another_group_failed(measure: Measure) -> dict[str, Any]:
    return {"groups": [group("research", "tool", 60, **{measure: rise(PAST, SUM_WITHIN)})]}


@STAGES
@spent
@pytest.mark.parametrize(
    ("rest", "verdict", "gated"),
    [
        pytest.param(nothing, "passed", {"half": "passed", "full": "passed"}, id="passes"),
        pytest.param(this_not_shown, "not_shown", {"half": "passed", "full": "not_shown"}, id="this limit not shown"),
        pytest.param(other_not_shown, "passed", {"half": "passed", "full": "not_shown"}, id="another not shown"),
        pytest.param(other_failed, "passed", {"half": "failed", "full": "failed"}, id="another limit failed"),
        pytest.param(quality_failed, "passed", {"half": "failed", "full": "failed"}, id="quality failed"),
        pytest.param(another_group_failed, "failed", {"half": "failed", "full": "failed"}, id="another group failed"),
    ],
)
def test_the_note_on_a_groups_total_changes_no_verdict_no_reason_and_no_pass(
    tmp_path: Path,
    stage: str,
    measure: Measure,
    rest: Callable[[Measure], dict[str, Any]],
    verdict: str,
    gated: dict[str, str],
) -> None:
    """Against the same stage with that one total within the limit."""

    def stage_with(total: tuple[float, Range]) -> ValidationReport:
        parts = rest(measure)
        groups = [dearer_in_sum(SONNET, "model", measure, total), *parts.pop("groups", [])]
        return compared(tmp_path, stage, groups=groups, **parts)

    noted, quiet = stage_with(SUM_PAST), stage_with(SUM_WITHIN)
    found, otherwise = check_limits(noted, thresholds()), check_limits(quiet, thresholds())
    notes = notes_naming(SONNET, held(noted, measure))
    assert (held(noted, measure).verdict, len(notes)) == (verdict, 1)
    assert [(r.measure, r.verdict, r.reasons) for r in found] == [(r.measure, r.verdict, r.reasons) for r in otherwise]

    gate_noted, gate_quiet = gate(noted, thresholds()), gate(quiet, thresholds())
    assert (gate_noted.verdict, gate_noted.passed) == (gated[stage], gated[stage] == "passed")
    assert (gate_quiet.verdict, gate_quiet.passed) == (gate_noted.verdict, gate_noted.passed)
    assert gate_noted.failures == gate_quiet.failures
    assert sum(notes[0] in text for text in gate_noted.notes) == 1
    assert [text for text in gate_noted.notes if notes[0] not in text] == gate_quiet.notes


@spent
@pytest.mark.parametrize(
    ("limit", "low", "noted"),
    [
        (0.1, 0.09, False),
        (0.1, 0.0999, False),
        (0.1, 0.1, False),
        (0.1, 0.100001, True),
        (0.1, 0.11, True),
        (0.25, 0.12, False),
        (0.25, 0.25, False),
        (0.25, 0.250001, True),
    ],
)
def test_a_groups_total_is_noted_only_when_the_low_end_of_its_range_is_above_the_limit(
    tmp_path: Path, measure: Measure, limit: float, low: float, noted: bool
) -> None:
    made = compared(tmp_path, groups=[dearer_in_sum(SONNET, "model", measure, (0.45, (low, 0.80)))])
    result = held(made, measure, **{f"max_{measure}_rise": limit})
    assert (result.verdict, result.reasons) == ("passed", [])
    assert [SONNET in note for note in result.notes] == [True] * noted


@spent
@pytest.mark.parametrize(
    ("setting", "questions", "pairs", "typical_pairs", "noted"),
    [
        pytest.param({}, 19, 38, 38, False, id="19 questions and 38 pairs"),
        pytest.param({}, 20, 20, 20, True, id="20 questions"),
        pytest.param({}, 20, 40, 3, True, id="20 questions and 3 typical pairs"),
        pytest.param({"min_group_questions": 5}, 4, 8, 8, False, id="4 questions of 5"),
        pytest.param({"min_group_questions": 5}, 5, 5, 5, True, id="5 questions of 5"),
        pytest.param({"min_group_questions": 21}, 20, 40, 40, False, id="20 questions of 21"),
    ],
)
def test_a_groups_total_is_noted_only_from_min_group_questions_compared_questions_on(
    tmp_path: Path,
    measure: Measure,
    setting: dict[str, int],
    questions: int,
    pairs: int,
    typical_pairs: int,
    noted: bool,
) -> None:
    """The stage has many questions of the kind where too few were compared and few where enough were, so counting
    those fails."""
    changed = rise(WITHIN, SUM_PAST, questions=questions, pairs=pairs, typical_pairs=typical_pairs)
    made = compared(tmp_path, groups=[group("research", "tool", 2 if noted else 60, **{measure: changed})])
    result = held(made, measure, **setting)
    assert (result.verdict, result.reasons) == ("passed", [])
    assert ["research" in note for note in result.notes] == [True] * noted


@STAGES
@spent
@pytest.mark.parametrize("in_sum_too", [(), (SONNET, "browse")], ids=["alone", "beside two dearer only in sum"])
def test_a_group_that_fails_by_its_typical_answer_has_no_second_line_about_its_total(
    tmp_path: Path, stage: str, measure: Measure, in_sum_too: tuple[str, ...]
) -> None:
    failing = group("research", "tool", 60, **{measure: rise(PAST, SUM_PAST)})
    kinds = {SONNET: "model", "browse": "tool"}
    made = compared(tmp_path, stage, groups=[failing, *(dearer_in_sum(n, kinds[n], measure) for n in in_sum_too)])
    result = held(made, measure)
    assert result.verdict == "failed"
    assert [naming(NAMES, [reason]) for reason in result.reasons] == [{"research"}]
    assert sorted(name for note in result.notes for name in naming(NAMES, [note])) == sorted(in_sum_too)

    of_gate = gate(made, thresholds())
    assert of_gate.verdict == "failed"
    assert ["research" in line for line in [*of_gate.failures, *of_gate.notes]].count(True) == 1


@STAGES
@spent
@groups_of_each_kind
@pytest.mark.parametrize(("setting", "few", "enough"), [({}, 19, 20), ({"min_group_questions": 5}, 4, 5)])
def test_too_few_pairs_with_the_measure_on_both_sides_never_fail_a_group_and_are_noted_with_their_number(
    tmp_path: Path, stage: str, measure: Measure, name: str, kind: str, setting: dict[str, int], few: int, enough: int
) -> None:
    """25 questions and 50 pairs were compared either way, so counting those fails."""

    def stage_with(typical_pairs: int) -> ValidationReport:
        changed = rise(PAST, SUM_WITHIN, questions=25, pairs=50, typical_pairs=typical_pairs)
        return compared(tmp_path, stage, groups=[group(name, kind, 60, **{measure: changed})])

    result = held(stage_with(few), measure, **setting)
    assert (result.verdict, result.reasons, len(result.notes)) == ("passed", [], 1)
    note = result.notes[0]
    assert naming(NAMES, [note]) == {name} and gives(note, str(few)) and "pair" in note
    of_gate = gate(stage_with(few), thresholds(**setting))
    assert (of_gate.verdict, of_gate.failures) == ("passed", [])
    assert sum(note in text for text in of_gate.notes) == 1

    result = held(stage_with(enough), measure, **setting)
    assert (result.verdict, result.notes) == ("failed", [])
    assert [naming(NAMES, [reason]) for reason in result.reasons] == [{name}]


@spent
@pytest.mark.parametrize(
    ("typical", "noted"), [((0.1, 0.30), 0), ((-0.05, 0.30), 0), (WITHIN, 0), ((0.100001, 0.30), 1)]
)
def test_too_few_pairs_are_noted_only_when_the_typical_answer_is_past_the_limit(
    tmp_path: Path, measure: Measure, typical: Range, noted: int
) -> None:
    changed = rise(typical, SUM_WITHIN, questions=25, pairs=50, typical_pairs=19)
    result = held(compared(tmp_path, groups=[group("research", "tool", 60, **{measure: changed})]), measure)
    assert (result.verdict, len(notes_naming("research", result)), len(result.notes)) == ("passed", noted, noted)


@spent
def test_a_group_that_too_few_pairs_kept_from_failing_is_still_noted_for_its_total(
    tmp_path: Path, measure: Measure
) -> None:
    changed = rise(PAST, SUM_PAST, questions=25, pairs=50, typical_pairs=19)
    result = held(compared(tmp_path, groups=[group("research", "tool", 60, **{measure: changed})]), measure)
    assert (result.verdict, result.reasons) == ("passed", [])
    notes = notes_naming("research", result)
    assert [note for note in notes if gives(note, "19") and "pair" in note]
    assert [note for note in notes if all(gives(note, number) for number in ("45.0", "12.0", "80.0", "10.0%"))]


@spent
def test_nineteen_questions_with_enough_pairs_dont_fail_a_group_and_are_noted_as_too_few_questions(
    tmp_path: Path, measure: Measure
) -> None:
    changed = rise(PAST, SUM_WITHIN, questions=19, pairs=38, typical_pairs=38)
    result = held(compared(tmp_path, groups=[group("research", "tool", 60, **{measure: changed})]), measure)
    assert (result.verdict, result.reasons, len(result.notes)) == ("passed", [], 1)
    note = result.notes[0]
    assert "research" in note and "question" in note and gives(note, "19")
