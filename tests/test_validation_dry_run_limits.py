"""``webench validate --dry-run`` says which limits a candidate is held to at half and full, and which stage fixed
them."""

import re
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tests.test_cli import VALIDATE, ValidateApi, v3
from tests.test_validation_fixed_thresholds import candidate_of, make_repo, next_candidate, plan, run, set_gate
from webench import api as real_api
from webench.cli import commands, env
from webench.validation.fixed_thresholds import FixedThresholds
from webench.validation.stages import Stage
from webench.validation.thresholds import Thresholds

NOT_WHOLLY_BELOW = "candidate minus base not wholly below 0"


class PlannedApi(ValidateApi):
    """``ValidateApi`` whose plan has these ``thresholds`` and ``fixed``."""

    thresholds = Thresholds()
    fixed: FixedThresholds | None = None

    def plan_validation(self, root: Path, req: real_api.ValidateRequest) -> real_api.ValidatePlan:
        planned = super().plan_validation(root, req)
        return planned.model_copy(update={"thresholds": self.thresholds, "fixed": self.fixed})


@pytest.fixture
def planned(monkeypatch: pytest.MonkeyPatch) -> PlannedApi:
    api = PlannedApi()
    monkeypatch.setattr(commands, "real_api", api)
    monkeypatch.setattr(env, "run_env", lambda root: {})
    return api


def dry_run(stage: str, capsys: pytest.CaptureFixture[str]) -> list[str]:
    """The lines ``webench validate <stage> --dry-run`` prints."""
    assert v3("validate", stage, *VALIDATE[2:], "--dry-run") == 0
    return capsys.readouterr().out.splitlines()


def starting(lines: list[str], start: str) -> list[str]:
    return [line for line in lines if line.startswith(start)]


def limits_line(lines: list[str]) -> str:
    """The one ``limits:`` line, which comes after the ``gate:`` line."""
    (gate,) = starting(lines, "gate:")
    limits = starting(lines, "limits:")
    assert len(limits) == 1, "not one limits: line"
    assert lines.index(limits[0]) > lines.index(gate)
    return limits[0]


def has_number(line: str, number: str) -> bool:
    return re.search(rf"(?<![\w.]){number}(?![\w%]|\.\d)", line) is not None


@pytest.mark.parametrize("stage", ["half", "full"])
@pytest.mark.parametrize(
    ("limits", "quality", "cost", "time"),
    [((0.02, 0.1, 0.1), "2.0", "10%", "10%"), ((0.025, 0.07, 0.29), "2.5", "7%", "29%")],
    ids=["the same cost and time", "numbers that don't scale exactly"],
)
def test_the_limits_line_names_every_limit_that_is_set(
    planned: PlannedApi,
    capsys: pytest.CaptureFixture[str],
    stage: str,
    limits: tuple[float, float, float],
    quality: str,
    cost: str,
    time: str,
) -> None:
    planned.thresholds = Thresholds(
        max_quality_loss=limits[0], max_cost_rise=limits[1], max_time_rise=limits[2], min_questions=41,
        min_group_questions=23,
    )  # fmt: skip
    line = limits_line(dry_run(stage, capsys))
    assert re.search(rf"quality at most {re.escape(quality)} points", line)
    assert re.search(rf"cost at most {cost}", line) and re.search(rf"time at most {time}", line)
    assert has_number(line, "41") and has_number(line, "23")


@pytest.mark.parametrize("stage", ["half", "full"])
@pytest.mark.parametrize(
    ("thresholds", "said", "unsaid"),
    [
        (Thresholds(max_quality_loss=0.03), "quality at most 3.0 points", ("cost", "time")),
        (Thresholds(max_cost_rise=0.12), "cost at most 12%", ("quality", "time")),
        (Thresholds(max_time_rise=0.4), "time at most 40%", ("quality", "cost")),
    ],
    ids=["quality", "cost", "time"],
)
def test_the_limits_line_leaves_out_a_limit_that_is_not_set(
    planned: PlannedApi,
    capsys: pytest.CaptureFixture[str],
    stage: str,
    thresholds: Thresholds,
    said: str,
    unsaid: tuple[str, str],
) -> None:
    planned.thresholds = thresholds
    line = limits_line(dry_run(stage, capsys))
    assert said in line and not any(measure in line for measure in unsaid)
    assert has_number(line, "2") and has_number(line, "20")  # min_questions and min_group_questions, by default


@pytest.mark.parametrize("stage", ["half", "full"])
def test_the_limits_line_says_when_none_is_set(
    planned: PlannedApi, capsys: pytest.CaptureFixture[str], stage: str
) -> None:
    assert limits_line(dry_run(stage, capsys)) == "limits: none set"


@pytest.mark.parametrize("thresholds", [Thresholds(), Thresholds(max_cost_rise=0.1)], ids=["none set", "one set"])
def test_the_limits_line_is_for_half_and_full_not_the_pilot(
    planned: PlannedApi, capsys: pytest.CaptureFixture[str], thresholds: Thresholds
) -> None:
    planned.thresholds = thresholds
    printed = {stage: len(starting(dry_run(stage, capsys), "limits:")) for stage in ("pilot", "half", "full")}
    assert printed == {"pilot": 0, "half": 1, "full": 1}


@pytest.mark.parametrize("fixed_by", ["half", "full"])
@pytest.mark.parametrize("stage", ["pilot", "half", "full"])
def test_a_line_says_which_stage_fixed_the_thresholds(
    planned: PlannedApi, capsys: pytest.CaptureFixture[str], stage: str, fixed_by: Stage
) -> None:
    assert starting(dry_run(stage, capsys), "fixed") == []
    planned.fixed = FixedThresholds(
        candidate="built:0.18.0+3fa9c1d2e4b7",
        stage=fixed_by,
        fixed_at=datetime(2026, 12, 1, tzinfo=UTC),
        thresholds=Thresholds(),
        agent_configs={"m@base": "0123456789abcdef"},
    )
    fixed = starting(dry_run(stage, capsys), "fixed")
    assert len(fixed) == 1, "not one line that starts with fixed"
    assert set(re.findall(r"\b(?:half|full)\b", fixed[0])) == {fixed_by}


def test_the_plan_holds_what_the_candidates_first_run_past_the_pilot_fixed(tmp_path: Path) -> None:
    root = make_repo(tmp_path, 3)
    set_gate(root, "max_cost_rise = 0.1\n")
    run(root, "pilot")
    assert plan(root, "half").fixed is None
    run(root, "half")
    for stage in ("pilot", "half", "full"):
        fixed = plan(root, stage).fixed
        assert fixed is not None, f"the {stage} plan doesn't say the thresholds are fixed"
        assert (fixed.candidate, fixed.stage) == (candidate_of(root), "half")
        assert fixed.thresholds == Thresholds(max_cost_rise=0.1)
    next_candidate(root)
    assert plan(root, "full").fixed is None


def test_the_older_quality_rule_is_printed_only_at_half_and_full_with_no_quality_limit_set(
    planned: PlannedApi, capsys: pytest.CaptureFixture[str]
) -> None:
    printed: dict[str, list[bool]] = {"pilot": [], "half": [], "full": []}
    for thresholds in (Thresholds(), Thresholds(max_cost_rise=0.1), Thresholds(max_quality_loss=0.02)):
        planned.thresholds = thresholds
        for stage, said in printed.items():
            said.append(NOT_WHOLLY_BELOW in "\n".join(dry_run(stage, capsys)))
    assert printed == {"pilot": [False, False, False], "half": [True, True, False], "full": [True, True, False]}
