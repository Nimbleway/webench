"""How many compared questions it takes for the whole comparison, one model or one kind of question to fail a limit,
and what the gate and ``webench validate`` say about the limits."""

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import SCORER, prompt
from tests.judge_fakes import FakeJudge
from tests.test_cli import VALIDATE, v3
from tests.test_compare import scored
from tests.test_validation_changes import BOTH_MODELS
from tests.test_validation_commands import plan_of, request, runtime_of
from tests.test_validation_gate_limits import STAGES, LimitsApi
from tests.test_validation_limits import MEASURES, SONNET, Measure, change, compared, diff, group, worse
from tests.test_validation_release import gate_file, make_root, with_gate
from tests.test_validation_report import BASE, CANDIDATE, PROMPTS, SOL, Part, answers, failed, report
from tests.validation_fakes import Workers
from webench.cli import commands, env
from webench.compare import compare
from webench.errors import UnreadableRelease
from webench.hashing import agent_config_hash
from webench.stats import PairedDiff
from webench.validation.changes import Change
from webench.validation.commands import validate
from webench.validation.gate import GateResult, gate
from webench.validation.limits import LimitResult, check_limits
from webench.validation.report import ValidationReport
from webench.validation.thresholds import Thresholds

LIMITS: dict[str, Any] = {"max_quality_loss": 0.02, "max_cost_rise": 0.1, "max_time_rise": 0.1}
PAST_RANGE: dict[Measure, tuple[float, float]] = {"quality": (0.03, 0.08), "cost": (0.11, 0.3), "time": (0.11, 0.3)}
SPENT: tuple[Measure, ...] = ("cost", "time")
SOL_NAME = "gpt-6.1-sol"


def counting(measure: Measure, part: PairedDiff | Change, questions: int | None, pairs: int) -> dict[str, Any]:
    """``part`` compared on that many ``questions``, with that many pairs of answers."""
    counts = {"n": pairs} if measure == "quality" else {"pairs": pairs, "typical_pairs": pairs}
    return {measure: part.model_copy(update={"questions": questions, **counts})}


def past(measure: Measure, questions: int | None, pairs: int = 400) -> dict[str, Any]:
    """A part of a report or group whose range (the typical answer's, for cost and time) is all past the limit."""
    return counting(measure, worse(measure, *PAST_RANGE[measure])[measure], questions, pairs)


def total_past(
    measure: Measure, questions: int | None, pairs: int = 400, *, typical_high: float = 0.05
) -> dict[str, Any]:
    """A part whose total is all past the limit and whose typical answer isn't."""
    return counting(measure, change(-0.05, typical_high, total=0.4, total_range=(0.11, 0.9)), questions, pairs)


def within(measure: Measure, questions: int | None = 200, pairs: int = 400) -> dict[str, Any]:
    return counting(measure, worse(measure, -0.01, 0.01)[measure], questions, pairs)


def unshown(measure: Measure, questions: int = 200) -> dict[str, Any]:
    """A part whose range runs from within the limit to past it."""
    return worse(measure, -0.01, 0.3, questions=questions)


def held(made: ValidationReport, measure: Measure, **settings: Any) -> LimitResult:
    """What the limit on ``measure`` found, with every limit set."""
    results = {found.measure: found for found in check_limits(made, Thresholds.model_validate({**LIMITS, **settings}))}
    assert list(results) == list(MEASURES)
    return results[measure]


def naming(names: tuple[str, ...], texts: list[str]) -> set[str]:
    return {name for name in names if any(name in text for text in texts)}


def numbers(text: str) -> set[float]:
    return {float(number) for number in re.findall(r"-?\d+(?:\.\d+)?", text)}


# measure, setting, too few compared questions (None: not recorded) and just enough
Count = tuple[Measure, dict[str, int], int | None, int]
SETTINGS: tuple[tuple[dict[str, int], int, int], ...] = (
    ({}, 19, 20),
    ({"min_group_questions": 5}, 4, 5),
    ({"min_group_questions": 2}, 1, 2),
    ({"min_group_questions": 150}, 149, 150),
)
COUNTS: list[Count] = [(measure, *setting) for measure in MEASURES for setting in SETTINGS]
COUNTS.append(("quality", {}, None, 20))


def of_count(value: object) -> str | None:
    """A case's part of a test id: a setting as its number."""
    return f"min {value.get('min_group_questions', 'default')}" if isinstance(value, dict) else None


@pytest.mark.parametrize("stage_questions", [60, 2])
@pytest.mark.parametrize(("measure", "setting", "fewer", "enough"), COUNTS, ids=of_count)
def test_a_group_fails_a_limit_only_from_min_group_questions_compared_questions_on(
    tmp_path: Path, measure: Measure, setting: dict[str, int], fewer: int | None, enough: int, stage_questions: int
) -> None:
    """The group with too few compared questions has many answers and the one with enough has few, so counting ``n`` or
    ``pairs`` instead fails, as does counting the stage's questions of that kind."""
    small = group("research", "tool", stage_questions, **past(measure, fewer, pairs=400))
    result = held(compared(tmp_path / "fewer", groups=[small]), measure, **setting)
    assert (result.verdict, result.reasons) == ("passed", [])

    counted = group("research", "tool", stage_questions, **past(measure, enough, pairs=enough))
    result = held(compared(tmp_path / "enough", groups=[counted]), measure, **setting)
    assert result.verdict == "failed" and naming(("research",), result.reasons)


@pytest.mark.parametrize("measure", SPENT)
@pytest.mark.parametrize("typical_high", [0.05, 0.3], ids=["typical within the limit", "typical not shown"])
@pytest.mark.parametrize(("questions", "noted"), [(200, [{SONNET}]), (19, [])])
def test_a_groups_total_past_the_limit_never_fails_it_and_is_noted_once_and_the_whole_comparisons_total_fails_it(
    tmp_path: Path, measure: Measure, typical_high: float, questions: int, noted: list[set[str]]
) -> None:
    dearer = group(**total_past(measure, questions, typical_high=typical_high))
    result = held(compared(tmp_path / "group", groups=[dearer]), measure)
    assert (result.verdict, result.reasons) == ("passed", [])
    assert [naming((SONNET,), [note]) for note in result.notes] == noted

    whole = total_past(measure, 200, typical_high=typical_high)
    result = held(compared(tmp_path / "whole", groups=[dearer], **whole), measure)
    assert result.verdict == "failed"
    assert [naming((SONNET,), [note]) for note in result.notes] == noted
    assert result.reasons and not naming((SONNET,), result.reasons)


NAMES = (SONNET, SOL_NAME, "browse", "extract", "research")


@STAGES
@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize(
    ("whole", "browse", "min_questions", "verdict", "gated"),
    [
        pytest.param(within, within, 2, "passed", {"half": "passed", "full": "passed"}, id="passed"),
        pytest.param(unshown, within, 2, "not_shown", {"half": "passed", "full": "not_shown"}, id="not shown"),
        pytest.param(within, within, 5, "not_shown", {"half": "passed", "full": "not_shown"}, id="few stage questions"),
        pytest.param(past, within, 2, "failed", {"half": "failed", "full": "failed"}, id="the whole failed"),
        pytest.param(within, past, 2, "failed", {"half": "failed", "full": "failed"}, id="another group failed"),
    ],
)
def test_a_group_past_the_limit_on_too_few_questions_is_one_note_and_leaves_the_verdict(
    tmp_path: Path,
    stage: str,
    measure: Measure,
    whole: Callable[[Measure, int], dict[str, Any]],
    browse: Callable[[Measure, int], dict[str, Any]],
    min_questions: int,
    verdict: str,
    gated: dict[str, str],
) -> None:
    groups = [
        group(SONNET, "model", 60, **past(measure, 19, pairs=38)),
        group(SOL_NAME, "model", 60, **within(measure, 19)),
        group("browse", "tool", 60, **browse(measure, 20)),
        group("extract", "tool", 60, **unshown(measure, 19)),
        group("research", "tool", 60, **past(measure, 7, pairs=14)),
    ]
    made = compared(tmp_path, stage, questions=4, groups=groups, **whole(measure, 200))
    thresholds = Thresholds.model_validate({**LIMITS, "min_questions": min_questions})
    results = check_limits(made, thresholds)
    (result,) = [found for found in results if found.measure == measure]
    assert result.verdict == verdict
    assert [naming(NAMES, [note]) for note in result.notes] == [{SONNET}, {"research"}]
    assert [re.findall(r"\b(?:19|7)\b", note) for note in result.notes] == [["19"], ["7"]]
    assert all("question" in note for note in result.notes)
    assert [found.notes for found in results if found.measure != measure] == [[], []]

    of_gate = gate(made, thresholds)
    assert of_gate.verdict == gated[stage]
    assert [sum(note in text for text in of_gate.notes) for note in result.notes] == [1, 1]
    assert not naming((SONNET, "research"), [*result.reasons, *of_gate.failures])


BROKEN: list[Any] = [
    *(pytest.param(measure, past(measure, 52), id=f"{measure} of the whole") for measure in MEASURES),
    *(pytest.param(measure, total_past(measure, 52), id=f"total {measure} of the whole") for measure in SPENT),
    *(
        pytest.param(measure, {"groups": [group("research", "tool", **past(measure, 20))]}, id=f"{measure} of a group")
        for measure in MEASURES
    ),
]


@pytest.mark.parametrize(("measure", "broken"), BROKEN)
def test_too_few_stage_questions_block_a_pass_but_never_hide_a_failure(
    tmp_path: Path, measure: Measure, broken: dict[str, Any]
) -> None:
    result = held(compared(tmp_path / "broken", questions=52, **broken), measure, min_questions=150)
    assert result.verdict == "failed" and result.reasons
    assert naming(("research",), result.reasons) == ({"research"} if "groups" in broken else set())

    small = group("research", "tool", **past(measure, 19))
    kept = compared(tmp_path / "kept", questions=52, groups=[small], **within(measure, 52))
    result = held(kept, measure, min_questions=150)
    assert result.verdict == "not_shown" and result.reasons
    assert held(kept, measure, min_questions=52).verdict == "passed"


@pytest.mark.parametrize(
    ("measure", "setting", "fewer", "enough", "broken"),
    [*((*count, past) for count in COUNTS), *((*count, total_past) for count in COUNTS if count[0] in SPENT)],
    ids=of_count,
)
def test_the_whole_comparison_fails_only_from_min_group_questions_compared_questions_on(
    tmp_path: Path,
    measure: Measure,
    setting: dict[str, int],
    fewer: int | None,
    enough: int,
    broken: Callable[[Measure, int | None, int], dict[str, Any]],
) -> None:
    """The stage has many questions where too few were compared and few where enough were, so counting those fails."""
    result = held(compared(tmp_path / "fewer", questions=400, **broken(measure, fewer, 400)), measure, **setting)
    assert (result.verdict, result.notes) == ("not_shown", []) and result.reasons
    result = held(compared(tmp_path / "enough", questions=2, **broken(measure, enough, enough)), measure, **setting)
    assert result.verdict == "failed" and result.reasons
    result = held(compared(tmp_path / "within", questions=10, **within(measure, fewer)), measure, **setting)
    assert (result.verdict, result.reasons, result.notes) == ("passed", [], [])


def test_every_quality_comparison_counts_the_distinct_questions_with_a_difference(tmp_path: Path) -> None:
    def counts(made: ValidationReport) -> dict[str, tuple[int, int | None]]:
        diffs = {"pooled": made.pooled, **{f"diff of {model.model}": model.diff for model in made.models}}
        diffs |= {g.name: g.quality for g in made.groups}
        return {name: (found.n, found.questions) for name, found in diffs.items() if found is not None}

    everything = [answers(config) for config in BOTH_MODELS]
    assert counts(report(tmp_path / "all", *everything, configs=BOTH_MODELS, resamples=10)) == {
        "pooled": (8, 4),
        f"diff of {SONNET}": (4, 4),
        f"diff of {SOL_NAME}": (4, 4),
        SONNET: (4, 4),
        SOL_NAME: (4, 4),
        "research": (4, 2),
        "search": (4, 2),
    }

    sol_lacks_q4 = [answers(BASE), answers(CANDIDATE), answers(SOL[0]), answers(SOL[1], ids="q1 q2 q3")]
    only_on_base = [answers(BASE, ids="q5"), answers(SOL[0], ids="q5")]
    asked = [*PROMPTS, prompt("q5")]
    made = report(
        tmp_path / "some", *sol_lacks_q4, *only_on_base, configs=BOTH_MODELS, prompts=asked, stage="full", resamples=10
    )
    assert counts(made) == {
        "pooled": (7, 4),
        f"diff of {SONNET}": (4, 4),
        f"diff of {SOL_NAME}": (3, 3),
        SONNET: (4, 4),
        SOL_NAME: (3, 3),
        "research": (4, 2),
        "search": (3, 2),
    }

    of_two = scored((CANDIDATE, {"q1": 8.0, "q2": 8.0, "q3": 8.0}), (BASE, {"q2": 5.0, "q3": 5.0, "q4": 5.0}))
    pair = agent_config_hash(CANDIDATE), agent_config_hash(BASE)
    assert compare(*pair, of_two, pairing="both_scored").diff.questions == 2


def test_the_release_files_min_group_questions_decides_the_gate_and_is_recorded(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    dearer = {"candidate": {"cost": 0.02}}  # twice the base's cost on each of the half stage's 16 questions
    for line, used, verdict in (
        ("", 20, "not_shown"),
        ("min_group_questions = 17\n", 17, "not_shown"),
        ("min_group_questions = 16\n", 16, "failed"),
        ("min_group_questions = 2\n", 2, "failed"),
    ):
        (root / "release.toml").write_text(with_gate("max_cost_rise = 0.1\n" + line))
        half = request(root, "half", out=root / f"out-{used}")  # a folder keeps the thresholds of its first half
        outcome = validate(root, half, {}, runtime_of(Workers(dearer)))
        assert [(limit.measure, limit.verdict) for limit in outcome.gate.limits] == [("cost", verdict)]
        assert outcome.gate.passed == (verdict != "failed")
        assert gate_file(outcome)["thresholds"]["min_group_questions"] == used
        assert plan_of(root, half).thresholds.min_group_questions == used

    (root / "release.toml").write_text(with_gate("min_group_questions = 1\n"))
    workers, judge = Workers(), FakeJudge()
    with pytest.raises(UnreadableRelease, match="min_group_questions"):
        validate(root, request(root, "full"), {}, runtime_of(workers, judge))
    assert workers.sessions == {} and judge.gathered == []


@pytest.fixture
def cli_api(monkeypatch: pytest.MonkeyPatch) -> LimitsApi:
    api = LimitsApi()
    monkeypatch.setattr(commands, "real_api", api)
    monkeypatch.setattr(env, "run_env", lambda root: {})
    return api


def test_validate_prints_each_limits_measured_change_its_range_and_the_limit(
    cli_api: LimitsApi, capsys: pytest.CaptureFixture[str]
) -> None:
    quality = {"measure": "quality", "verdict": "passed", "limit": 0.035, "change": -0.012, "ci95": (-0.026, 0.004)}
    cost = {"measure": "cost", "verdict": "passed", "limit": 0.155, "change": 0.083, "ci95": (-0.027, 0.146)}
    limits = [LimitResult.model_validate(quality), LimitResult.model_validate({**cost, "total": 0.111})]
    cli_api.result = GateResult(
        stage="half", passed=True, failures=[], thresholds=Thresholds(), verdict="passed", limits=limits
    )
    assert v3(*VALIDATE) == 0
    lines = capsys.readouterr().out.splitlines()
    (of_quality,) = [line for line in lines if "quality" in line]
    (of_cost,) = [line for line in lines if "cost" in line]
    assert "points" in of_quality and numbers(of_quality) >= {-1.2, -2.6, 0.4, 3.5}
    assert "%" in of_cost and numbers(of_cost) >= {8.3, -2.7, 14.6, 11.1, 15.5}
    typical_first = of_cost.index("typical") < of_cost.index("total")
    assert typical_first == (of_cost.index("8.3") < of_cost.index("11.1"))


@pytest.mark.parametrize("both_failed", ["q4", "q1 q2 q3 q4"], ids=["one question failed", "every question failed"])
def test_groups_have_no_quality_without_a_scorer_version_when_a_question_failed_on_both_sides(
    tmp_path: Path, both_failed: str
) -> None:
    answered = " ".join(question for question in ("q1", "q2", "q3", "q4") if question not in both_failed)
    parts: list[Part] = [answers(config, 5.0, answered) for config in BOTH_MODELS]
    parts += [failed(config, question, "vendor_error") for config in BOTH_MODELS for question in both_failed.split()]
    for scorer_version, has_quality in ((SCORER, True), (None, False)):
        folder = tmp_path / str(has_quality)
        made = report(folder, *parts, configs=BOTH_MODELS, scorer_version=scorer_version, resamples=10)
        found = {g.name: g.quality is not None for g in made.groups}
        assert found == dict.fromkeys((SONNET, SOL_NAME, "research", "search"), has_quality)


@STAGES
@pytest.mark.parametrize(("low", "high", "measured"), [(-0.018, -0.002, -1.4), (-0.014, -0.002, -1.1)])
def test_the_gates_note_on_a_loss_within_the_limit_says_it_is_shown_to_be_worse_and_by_how_much(
    tmp_path: Path, stage: str, low: float, high: float, measured: float
) -> None:
    result = gate(compared(tmp_path, stage, quality=diff(low, high)), Thresholds(max_quality_loss=0.02))
    assert (result.verdict, result.failures) == ("passed", [])
    (note,) = [note for note in result.notes if "quality" in note]
    assert "shown to be worse" in note and "not shown" not in note
    assert "points" in note and measured in numbers(note)
