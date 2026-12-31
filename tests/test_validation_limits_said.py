"""What a validation says about its limits, and a run overtaken by another process: which number is for passing and
which for a group, which threshold was fixed and which is asked for now, and why a sum past the limit didn't count."""

import re
from pathlib import Path

import pytest

from tests.judge_fakes import FakeJudge
from tests.test_validation_commands import runtime_of
from tests.test_validation_dry_run_limits import PlannedApi, dry_run, has_number, limits_line
from tests.test_validation_fixed_thresholds import make_repo, run, set_gate
from tests.test_validation_release import gate_file
from tests.test_validation_time_limit import SlowerOnOneQuestion
from tests.validation_fakes import Workers
from webench.cli import commands, env
from webench.errors import GateThresholdsChanged
from webench.validation.thresholds import Thresholds


@pytest.fixture
def planned(monkeypatch: pytest.MonkeyPatch) -> PlannedApi:
    api = PlannedApi()
    monkeypatch.setattr(commands, "real_api", api)
    monkeypatch.setattr(env, "run_env", lambda root: {})
    return api


@pytest.mark.parametrize("stage", ["half", "full"])
@pytest.mark.parametrize(("to_pass", "to_fail_a_group"), [(41, 23), (7, 60)])
def test_the_limits_line_says_which_number_of_questions_is_for_a_pass_and_which_for_a_failing_group(
    planned: PlannedApi, capsys: pytest.CaptureFixture[str], stage: str, to_pass: int, to_fail_a_group: int
) -> None:
    planned.thresholds = Thresholds(max_cost_rise=0.12, min_questions=to_pass, min_group_questions=to_fail_a_group)
    passing, _, failing = limits_line(dry_run(stage, capsys)).partition("group")
    assert "pass" in passing and "fail" in failing
    assert has_number(passing, str(to_pass)) and not has_number(passing, str(to_fail_a_group))
    assert has_number(failing, str(to_fail_a_group)) and not has_number(failing, str(to_pass))


@pytest.mark.parametrize(
    ("name", "then", "now"),
    [("max_cost_rise", "0.1", "0.2"), ("max_cost_rise", "0.2", "0.1"), ("min_questions", "41", "3")],
)
def test_the_refusal_says_the_fixed_threshold_as_what_it_was_and_the_new_one_as_what_it_is_now(
    tmp_path: Path, name: str, then: str, now: str
) -> None:
    root = make_repo(tmp_path, 1)
    set_gate(root, f"{name} = {then}\n")
    run(root, "half")
    set_gate(root, f"{name} = {now}\n")
    with pytest.raises(GateThresholdsChanged) as refused:
        run(root, "full")
    message = str(refused.value)
    assert re.search(rf"\bwas {re.escape(then)}(?!\.?\d)", message)
    assert re.search(rf"\bnow {re.escape(now)}(?!\.?\d)", message)
    assert re.search(r"\bput (?:it|them) back\b", message) and "--out" in message


@pytest.mark.parametrize("stage", ["half", "full"])
def test_a_run_whose_thresholds_another_process_fixes_after_its_set_up_is_refused_before_it_asks(
    tmp_path: Path, stage: str
) -> None:
    """``versions`` is read once the run is set up and before it asks. The other process leaves its answers unjudged, so
    a run that isn't refused has something to judge at half and something to ask at full."""
    root = make_repo(tmp_path)
    set_gate(root, "max_cost_rise = 0.1\n")
    others: list[Path] = []

    def meanwhile() -> dict[str, str]:
        set_gate(root, "max_cost_rise = 0.2\n")
        others.append(run(root, "half", judge=False).run_dir)
        set_gate(root, "max_cost_rise = 0.1\n")
        return {"webench": "0.1.0"}

    workers, judge = Workers(), FakeJudge()
    with pytest.raises(GateThresholdsChanged, match="max_cost_rise"):
        run(root, stage, runtime_of(workers, judge, versions=meanwhile))
    assert len(others) == 1 and (others[0] / "stages" / "half" / "gate.json").is_file()
    assert (workers.asked(), judge.gathered, judge.scored) == (set(), [], [])


def test_the_note_on_a_sum_past_the_limit_that_didnt_count_says_its_range_isnt_wholly_past_it(tmp_path: Path) -> None:
    root = make_repo(tmp_path, 20)
    set_gate(root, "max_time_rise = 0.1\nmin_questions = 20\n")
    stored = gate_file(run(root, "full", runtime_of(SlowerOnOneQuestion())))
    (limit,) = stored["limits"]
    assert (limit["measure"], limit["verdict"]) == ("time", "passed") and limit["total"] > 0.1
    (note,) = limit["notes"]
    assert note in stored["notes"]
    assert re.search(r"\brange (?:isn't|is not) wholly past the limit", note)
