"""``webench release report``: one verdict over the pilot ``release run`` made and the stages ``validate`` added."""

import json
from pathlib import Path
from typing import Any

import pytest

from tests.judge_fakes import dims
from tests.release_run_fakes import NEXT_DAY, Outside, attempt, make_root, written
from tests.validation_fakes import Workers
from webench.api import release_report, validate
from webench.built_from import BUILT_FROM_FILE
from webench.errors import OldRunFolder, RunReportSourceMissing, StageMismatch, StagesOutOfOrder, UploadOntoItself
from webench.validation.commands import ValidateOutcome
from webench.validation.report import latest_report
from webench.validation.setup import ValidateRequest


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


def stage(root: Path, name: str, outside: Outside, **over: Any) -> ValidateOutcome:
    """``validate --stage <name>`` into the run's validation folder, as the release workflow runs it."""
    fields: dict[str, Any] = {"stage": name, "suite": "fresh", "candidate": str(root / "out" / "candidate")}
    fields |= {"baseline": "0.18.0", "out": root / "out" / "validation", "cache": root / ".cache"}
    fields |= {"built_from": root / BUILT_FROM_FILE}
    return validate(root, ValidateRequest.model_validate({**fields, **over}), {}, outside.runtime())


def report(root: Path, outside: Outside) -> dict[str, Any]:
    release_report(root / "out", runtime=outside.runtime())
    return written(root, "release_result.json")


def test_every_stage_passed_is_a_passed_release_with_every_stages_spend(root: Path) -> None:
    attempt(root, Outside())
    half, full = stage(root, "half", Outside()), stage(root, "full", Outside())
    result = report(root, Outside())
    assert (result["result"], result["stages"], result["failures"]) == ("passed", ["pilot", "half", "full"], [])
    assert result["spent_usd"] == pytest.approx(0.48 + half.spend.total_usd + full.spend.total_usd)
    stages = written(root, "run_report.json")["validation"]
    assert [entry["stage"] for entry in stages] == ["pilot", "half", "full"]


def test_a_stage_not_run_yet_is_incomplete(root: Path) -> None:
    attempt(root, Outside())
    stage(root, "half", Outside())
    result = report(root, Outside())
    assert (result["result"], result["stages"]) == ("incomplete", ["pilot", "half"])
    assert result["stopped"] == "full not run yet: a release needs every stage through full"


def test_the_first_failed_stage_decides_with_its_gate_failures(root: Path) -> None:
    attempt(root, Outside())
    failing = Outside(workers=Workers(by_side={"candidate": {"ok": False}}))
    half = stage(root, "half", failing)
    result = report(root, Outside())
    assert not half.gate.passed and result["result"] == "gate_failed"
    assert result["failures"] == half.gate.failures and result["stages"] == ["pilot", "half"]


def test_a_stage_its_cap_stopped_is_incomplete(root: Path) -> None:
    attempt(root, Outside())
    capped = stage(root, "half", Outside(), max_usd=0.05)
    result = report(root, Outside())
    assert capped.unfinished and (result["result"], result["stopped"]) == ("incomplete", capped.stopped)


def test_running_it_again_changes_nothing(root: Path) -> None:
    attempt(root, Outside())
    stage(root, "half", Outside())
    first = report(root, Outside())
    assert report(root, Outside(day=NEXT_DAY)) == first


def test_without_a_release_run_there_is_nothing_to_report(root: Path) -> None:
    (root / "out").mkdir()
    with pytest.raises(RunReportSourceMissing, match="release run first"):
        release_report(root / "out", runtime=Outside().runtime())


def test_a_stage_whose_judge_failed_with_its_gate_is_incomplete_as_release_run_would_say(root: Path) -> None:
    attempt(root, Outside())
    failing = Outside()
    failing.judge.raises["An answer."] = "the judge is down"
    half = stage(root, "half", failing)
    result = report(root, Outside())
    assert half.judge_failed and not half.gate.passed and result["result"] == "incomplete"


def test_a_stage_whose_judgings_failed_without_stopping_is_incomplete_when_its_gate_failed(root: Path) -> None:
    attempt(root, Outside())
    failing = Outside()
    failing.judge.judgements["An answer."] = dims(1.0, errors=3)
    half = stage(root, "half", failing)
    result = report(root, Outside())
    assert half.judge_failed and half.stopped is None and not half.passed
    assert result["result"] == "incomplete"


def test_a_release_run_after_the_report_keeps_the_verdict_over_every_stage(root: Path) -> None:
    attempt(root, Outside())
    stage(root, "half", Outside(workers=Workers(by_side={"candidate": {"ok": False}})))
    assert report(root, Outside())["result"] == "gate_failed"
    attempt(root, Outside())
    result, run_report = written(root, "release_result.json"), written(root, "run_report.json")
    assert (result["result"], result["stages"]) == ("gate_failed", ["pilot", "half"])
    assert [entry["stage"] for entry in run_report["validation"]] == ["pilot", "half"]


def test_a_release_run_after_a_failed_half_gives_the_verdict_over_every_stage_without_the_report(root: Path) -> None:
    assert attempt(root, Outside()).result.result == "passed"
    stage(root, "half", Outside(workers=Workers(by_side={"candidate": {"ok": False}})))
    outcome = attempt(root, Outside())
    assert (outcome.result.result, outcome.result.stages) == ("gate_failed", ["pilot", "half"])
    assert outcome.exit_code != 0


def test_a_release_run_under_later_stages_asks_nothing_again_for_the_pilot(root: Path) -> None:
    attempt(root, Outside())
    stage(root, "half", Outside())
    pilot = root / "out" / "validation" / "stages" / "pilot" / "outcome.json"
    before = pilot.read_bytes()
    again = Outside()
    outcome = attempt(root, again)
    assert again.asked() == [] and pilot.read_bytes() == before
    assert (outcome.result.result, outcome.result.stages) == ("incomplete", ["pilot", "half"])


def test_a_folder_from_before_stages_is_refused_by_the_report(root: Path) -> None:
    attempt(root, Outside())
    result_file = root / "out" / "release_result.json"
    old = json.loads(result_file.read_text())
    old.pop("stages")
    result_file.write_text(json.dumps(old))
    with pytest.raises(OldRunFolder, match="before validation stages"):
        report(root, Outside())
    assert json.loads(result_file.read_text()) == old


def test_full_run_without_half_is_refused_and_named(root: Path) -> None:
    attempt(root, Outside())
    stage(root, "full", Outside())
    with pytest.raises(StagesOutOfOrder, match="run webench validate half"):
        report(root, Outside())


def test_a_stage_run_on_another_candidate_is_refused(root: Path) -> None:
    attempt(root, Outside())
    stage(root, "half", Outside())
    outcome = root / "out" / "validation" / "stages" / "half" / "outcome.json"
    outcome.write_text(outcome.read_text().replace('"candidate_release": "', '"candidate_release": "other-'))
    with pytest.raises(StageMismatch, match="half ran on other-"):
        report(root, Outside())


def test_a_later_stage_that_can_still_change_reports_its_own_gate_reasons(root: Path) -> None:
    attempt(root, Outside())
    failing = Outside(workers=Workers(by_side={"candidate": {"ok": False}}))
    failing.judge.judgements["An answer."] = dims(1.0, errors=3)
    half = stage(root, "half", failing)
    result = report(root, Outside())
    assert half.can_change and result["result"] == "incomplete"
    assert result["failures"] == half.gate.failures


def test_results_inside_the_run_folder_are_refused_before_anything_is_written(root: Path) -> None:
    attempt(root, Outside())
    stage(root, "half", Outside())
    before = written(root, "release_result.json")
    with pytest.raises(UploadOntoItself):
        release_report(root / "out", results=str(root / "out" / "copy"), runtime=Outside().runtime())
    assert written(root, "release_result.json") == before


def test_replay_reads_the_stage_report_written_last(root: Path) -> None:
    attempt(root, Outside())
    stage(root, "half", Outside())
    stage(root, "pilot", Outside(day=NEXT_DAY))
    latest = latest_report(root / "out" / "validation")
    assert latest is not None and latest.stage == "pilot"
