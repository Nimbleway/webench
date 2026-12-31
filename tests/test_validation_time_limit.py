"""How the limit on time treats a few very slow answers: the typical answer has to be within it, and the summed time
only counts once its whole range is past it. The limit on cost still needs the measured sum within it."""

from pathlib import Path
from typing import Any

import pytest

from tests.test_validation_commands import runtime_of
from tests.test_validation_fixed_thresholds import make_repo, run, set_gate
from tests.test_validation_gate_limits import named
from tests.test_validation_limits import NOISE, Measure, change, compared, group
from tests.test_validation_limits_groups import numbers, past
from tests.test_validation_release import gate_file
from tests.validation_fakes import FakeWorker, Workers
from webench.agent.loop import Turn
from webench.agent.wire import AnswerLine, Job
from webench.models import AgentConfig
from webench.validation.changes import Change
from webench.validation.limits import LimitResult, check_limits, described
from webench.validation.thresholds import Thresholds

Range = tuple[float, float]
REACHES_INSIDE = change(-0.05, 0.05, total=0.19, total_range=(-0.10, 0.60))  # past a 0.1 limit as measured


def held(
    tmp_path: Path,
    measure: Measure,
    whole: Change,
    *,
    limit: float = 0.1,
    settings: dict[str, int] | None = None,
    **parts: Any,
) -> LimitResult:
    """What a ``limit`` on ``measure`` alone finds when ``whole`` is its change over every model."""
    made = compared(tmp_path, **{measure: whole, **parts})
    (result,) = check_limits(made, Thresholds.model_validate({f"max_{measure}_rise": limit, **(settings or {})}))
    assert (result.measure, result.limit) == (measure, limit)
    return result


@pytest.mark.parametrize(
    ("limit", "typical", "total", "total_range"),
    [
        pytest.param(0.1, (-0.05, 0.05), 0.19, (-0.10, 0.60), id="well over"),
        pytest.param(0.1, (-0.05, 0.05), 0.100001, (0.02, 0.3), id="just over"),
        pytest.param(0.1, (-0.05, 0.05), 25.0, (0.099, 80.0), id="26 times as long"),
        pytest.param(0.1, (-0.05, 0.05), 0.4, (0.1, 0.9), id="range from the limit"),
        pytest.param(0.1, (-0.05, 0.05), 0.4, (0.1 + NOISE, 0.9), id="range from the limit, off by noise"),
        pytest.param(0.1, (-0.05, 0.1), 0.19, (-0.10, 0.60), id="typical up to the limit"),
        pytest.param(0.1, (-0.05, 0.1 + NOISE), 0.19, (-0.10, 0.60), id="typical up to the limit, off by noise"),
        pytest.param(0.25, (0.11, 0.24), 0.26, (0.2, 0.5), id="another limit"),
    ],
)
def test_time_passes_however_high_its_sum_measures_while_the_sums_range_reaches_the_limit_and_cost_does_not(
    tmp_path: Path, limit: float, typical: Range, total: float, total_range: Range
) -> None:
    whole = change(*typical, total=total, total_range=total_range)
    time = held(tmp_path / "time", "time", whole, limit=limit)
    assert (time.verdict, time.reasons) == ("passed", [])
    assert (time.change, time.ci95, time.total) == (whole.typical.change, typical, total)

    cost = held(tmp_path / "cost", "cost", whole, limit=limit)
    assert (cost.verdict, cost.notes, cost.total) == ("not_shown", [], total) and cost.reasons


@pytest.mark.parametrize("measure", ["time", "cost"])
def test_the_line_printed_for_a_limit_still_gives_the_sums_measured_change(tmp_path: Path, measure: Measure) -> None:
    assert 19.0 in numbers(described(held(tmp_path, measure, REACHES_INSIDE)))


@pytest.mark.parametrize(
    ("limit", "typical", "total_range"),
    [
        pytest.param(0.1, (-0.05, 0.05), (0.11, 0.9), id="over"),
        pytest.param(0.1, (-0.05, 0.05), (0.100001, 0.9), id="just over"),
        pytest.param(0.1, (-0.5, -0.3), (0.11, 0.9), id="the typical answer faster"),
        pytest.param(0.1, (-0.05, 0.3), (0.11, 0.9), id="the typical answer not shown"),
        pytest.param(0.25, (-0.05, 0.05), (0.26, 0.9), id="another limit"),
    ],
)
def test_time_fails_once_its_sums_whole_range_is_past_the_limit(
    tmp_path: Path, limit: float, typical: Range, total_range: Range
) -> None:
    result = held(tmp_path, "time", change(*typical, total=0.4, total_range=total_range), limit=limit)
    assert (result.verdict, result.notes, result.total) == ("failed", [], 0.4) and result.reasons


@pytest.mark.parametrize("typical_high", [0.12, 0.100001])
@pytest.mark.parametrize(
    ("total", "total_range"),
    [
        pytest.param(0.02, (-0.04, 0.06), id="sum within"),
        pytest.param(-0.3, (-0.5, -0.2), id="sum shown shorter"),
        pytest.param(0.19, (-0.10, 0.60), id="sum over as measured"),
    ],
)
def test_time_is_not_shown_while_the_typical_range_reaches_past_the_limit_whatever_the_sum(
    tmp_path: Path, typical_high: float, total: float, total_range: Range
) -> None:
    result = held(tmp_path, "time", change(-0.05, typical_high, total=total, total_range=total_range))
    assert (result.verdict, result.notes) == ("not_shown", []) and result.reasons


def test_the_note_on_a_sum_that_was_not_counted_gives_its_change_its_range_and_the_limit(tmp_path: Path) -> None:
    whole = change(-0.05, 0.05, total=0.19, total_range=(-0.07, 0.64))
    result = held(tmp_path, "time", whole, limit=0.12)
    assert (result.verdict, len(result.notes)) == ("passed", 1)
    (note,) = result.notes
    assert "\n" not in note and named([note]) == {"time"}
    assert numbers(note) >= {19.0, -7.0, 64.0, 12.0}


@pytest.mark.parametrize(
    ("total", "notes"),
    [
        pytest.param(0.02, 0, id="within"),
        pytest.param(0.1, 0, id="at the limit"),
        pytest.param(0.1 + NOISE, 0, id="off the limit by noise"),
        pytest.param(0.100001, 1, id="just over"),
    ],
)
def test_time_that_passes_has_the_note_only_when_its_sum_measures_past_the_limit(
    tmp_path: Path, total: float, notes: int
) -> None:
    result = held(tmp_path, "time", change(-0.05, 0.05, total=total, total_range=(-0.1, 0.3)))
    assert (result.verdict, len(result.notes)) == ("passed", notes)


def test_time_that_a_group_fails_has_no_note_on_its_sum(tmp_path: Path) -> None:
    result = held(tmp_path, "time", REACHES_INSIDE, groups=[group("research", "tool", **past("time", 20))])
    assert (result.verdict, result.notes) == ("failed", [])


def test_the_note_on_the_sum_stands_beside_the_one_on_a_small_group(tmp_path: Path) -> None:
    result = held(tmp_path, "time", REACHES_INSIDE, groups=[group("research", "tool", **past("time", 7))])
    assert result.verdict == "passed"
    assert sorted("research" in note for note in result.notes) == [False, True]


@pytest.mark.parametrize(
    ("settings", "fewer", "enough"), [({}, 19, 20), ({"min_group_questions": 5}, 4, 5)], ids=["20 by default", "5 set"]
)
def test_a_sum_wholly_past_the_limit_on_too_few_compared_questions_keeps_time_from_passing(
    tmp_path: Path, settings: dict[str, int], fewer: int, enough: int
) -> None:
    """The stage has plenty of questions either way: what counts is how many both sides answered."""

    def of(questions: int, total_range: Range) -> LimitResult:
        whole = change(-0.05, 0.05, total=0.4, total_range=total_range, questions=questions)
        return held(tmp_path / f"{questions} {total_range}", "time", whole, settings=settings, questions=400)

    too_few = of(fewer, (0.11, 0.9))
    assert (too_few.verdict, too_few.notes) == ("not_shown", []) and too_few.reasons
    assert of(enough, (0.11, 0.9)).verdict == "failed"
    reaches_inside = of(fewer, (0.09, 0.9))
    assert (reaches_inside.verdict, len(reaches_inside.notes)) == ("passed", 1)


@pytest.mark.parametrize(("questions", "verdict", "notes"), [(149, "not_shown", 0), (150, "passed", 1)])
def test_time_with_a_sum_measured_past_the_limit_passes_only_from_min_questions_stage_questions_on(
    tmp_path: Path, questions: int, verdict: str, notes: int
) -> None:
    result = held(tmp_path, "time", REACHES_INSIDE, settings={"min_questions": 150}, questions=questions)
    assert (result.verdict, len(result.notes), bool(result.reasons)) == (verdict, notes, verdict != "passed")


class OneSlowQuestion(FakeWorker):
    """Answers each question in a second, and ``s1`` in ``slowest_s``."""

    def __init__(self, slowest_s: float) -> None:
        super().__init__()
        self.slowest_s = slowest_s

    def _answer(self, job: Job) -> None:
        self.out -= 1
        turns = [Turn(self.slowest_s if job.prompt_id == "s1" else 1.0, 100, 10, self.cost)]
        self.lines.put_nowait(AnswerLine(job.prompt_id, True, "An answer.", None, 1, turns, [], []))


class SlowerOnOneQuestion(Workers):
    """The one slow question takes the candidate 140 s and every other agent config 100 s."""

    async def __call__(self, config: AgentConfig) -> FakeWorker:
        self.sessions[config.name] = OneSlowQuestion(140.0 if config.side == "candidate" else 100.0)
        return self.sessions[config.name]


def test_a_full_release_whose_only_doubt_was_its_summed_seconds_passes_and_its_gate_file_says_so(
    tmp_path: Path,
) -> None:
    """The base takes 19 + 100 = 119 s and the candidate 19 + 140 = 159 s, 33.6% more, all of it on one question of 20.
    A resample without that question (more than one in three) has no rise at all, so the sum's range starts at 0; one
    with it four times has a typical rise of 1.4^(4/20), 7%, so the typical range stays within 10%."""
    root = make_repo(tmp_path, 20)
    set_gate(root, "max_time_rise = 0.1\nmin_questions = 20\n")
    outcome = run(root, "full", runtime_of(SlowerOnOneQuestion()))
    assert (outcome.gate.verdict, outcome.gate.failures, outcome.exit_code) == ("passed", [], 0)

    stored = gate_file(outcome)
    (limit,) = stored["limits"]
    assert (stored["passed"], limit["measure"], limit["verdict"]) == (True, "time", "passed")
    assert limit["total"] == pytest.approx(40 / 119)
    (note,) = limit["notes"]
    assert named([note]) == {"time"} and numbers(note) >= {33.6, 0.0, 10.0}
    assert sum(note in text for text in stored["notes"]) == 1
