"""``webench release run`` after ``webench validate pilot`` ran another build into its validation folder: the pilot's
gate and outcome there are about that one, so the result's own candidate is piloted again from its stored answers."""

import json
from pathlib import Path
from typing import Any

import pytest

from tests.release_run_fakes import NEXT_DAY, Outside, ServedBaseline, attempt, make_root, written
from tests.release_run_targets_fakes import RESULTS, StoredOutside
from tests.storage_fakes import MemoryStore
from tests.test_release_report import stage
from tests.test_release_report_own_candidate import reported_candidate
from tests.test_release_run_own_candidate import RESULT_FILES, other_candidate, recorded, result_files
from tests.test_release_run_tables_release import NEWER, OTHERS, TablesRelease, as_recorded_before, recorded_over
from tests.test_release_run_upload import BUILT, PILOTED, RECORDS, assert_finished_upload
from tests.test_validation_final_failures import FailsForGood
from tests.validation_fakes import Workers
from webench.validation.commands import ValidateOutcome

PILOT = "validation/stages/pilot"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


def assert_all_about(root: Path, uploaded: dict[str, bytes], release: str, verdict: str = "passed") -> None:
    """The result, the report and the pilot's outcome, gate and report are about the pilot of ``release``, which ended
    in ``verdict``, in the folder and in the upload."""
    passed = verdict == "passed"
    assert_finished_upload(root, uploaded, RECORDS | BUILT | PILOTED | set(RESULT_FILES))
    result, report = (json.loads(uploaded[name]) for name in RESULT_FILES)
    assert (result["result"], result["candidate_release"], report["gate"]["result"]) == (verdict, release, verdict)
    [pilot] = report["validation"]
    assert (pilot["outcome"], pilot["gate"]) == (f"{PILOT}/outcome.json", f"{PILOT}/gate.json")
    outcome, gate, measured = (json.loads(uploaded[pilot[name]]) for name in ("outcome", "gate", "report"))
    assert (outcome["candidate_release"], outcome["passed"], gate["passed"]) == (release, passed, passed)
    assert result["failures"] == report["gate"]["failures"] == gate["failures"]
    assert {model["candidate_config"]["release"] for model in measured["models"]} == {release}


def assert_given_back(root: Path, baseline: ServedBaseline) -> None:
    held, again = result_files(root), StoredOutside(day=NEXT_DAY, baseline=baseline)
    attempt(root, again)
    assert (again.started, again.scorers) == (0, 0) and result_files(root) == held


def pilot_of_another(root: Path, monkeypatch: pytest.MonkeyPatch, workers: Workers, **over: Any) -> ValidateOutcome:
    """``validate pilot`` of another candidate than the run's, into the run's validation folder."""
    candidate = str(other_candidate(root, monkeypatch))
    return stage(root, "pilot", Outside(workers=workers), candidate=candidate, **over)


@pytest.mark.parametrize(
    ("workers", "max_usd", "ended"),
    [(Workers, None, (True, False)), (FailsForGood, None, (False, False)), (Workers, 0.50, (False, True))],
    ids=["passed", "failed its gate", "stopped by its cap"],
)
def test_after_a_pilot_of_another_candidate_the_results_own_is_piloted_again_from_its_stored_answers(
    root: Path, monkeypatch: pytest.MonkeyPatch, workers: type[Workers], max_usd: float | None, ended: tuple[bool, bool]
) -> None:
    store = MemoryStore()
    candidate = recorded(root, "passed", store)
    first = written(root, "release_result.json")
    other = pilot_of_another(root, monkeypatch, workers(), max_usd=max_usd)
    assert (other.passed, other.unfinished) == ended and other.candidate_release != candidate

    again = StoredOutside(day=NEXT_DAY, store=store)
    outcome = attempt(root, again, results=RESULTS)

    assert (again.asked(), again.judge.scored, outcome.exit_code) == ([], [], 0)
    of_the_attempt = "budget_bound_usd"  # what this attempt could spend: nothing
    assert {**written(root, "release_result.json"), of_the_attempt: 0} == {**first, of_the_attempt: 0}
    assert_all_about(root, again.uploaded(), str(candidate))
    assert_given_back(root, ServedBaseline())


def test_after_a_passed_pilot_of_another_candidate_a_run_that_failed_its_gate_is_piloted_again_and_fails_it_again(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its answers all stand, those that failed for good too, so nothing is asked, and the other's passed gate isn't
    left beside its result."""
    store = MemoryStore()
    candidate = recorded(root, "gate_failed", store)
    first = written(root, "release_result.json")
    other = pilot_of_another(root, monkeypatch, Workers())
    assert (other.passed, other.unfinished) == (True, False) and other.candidate_release != candidate

    again = StoredOutside(day=NEXT_DAY, store=store)
    outcome = attempt(root, again, results=RESULTS)

    assert (again.asked(), again.judge.scored, outcome.exit_code) == ([], [], 1)
    of_the_attempt = "budget_bound_usd"  # what this attempt could spend: nothing
    assert {**written(root, "release_result.json"), of_the_attempt: 0} == {**first, of_the_attempt: 0}
    assert first["failed"] == 2 and first["failures"]
    assert_all_about(root, again.uploaded(), str(candidate), "gate_failed")
    assert_given_back(root, ServedBaseline())


def test_after_a_pilot_over_newer_tables_a_result_recorded_without_its_tables_is_replaced_by_that_pilots(
    root: Path,
) -> None:
    """The candidate's files are the same, and today's build of them is the one over the newer tables."""
    store, newer = MemoryStore(), TablesRelease(NEWER, OTHERS)
    recorded_over(root, "passed", store)
    as_recorded_before(root)
    candidate = reported_candidate(root)
    assert stage(root, "pilot", Outside(baseline=newer)).candidate_release == f"{NEWER}+{candidate}"

    again = StoredOutside(day=NEXT_DAY, store=store, baseline=newer)
    outcome = attempt(root, again, results=RESULTS)

    assert (again.asked(), again.judge.scored, outcome.exit_code) == ([], [], 0)
    assert outcome.result.tables_release == NEWER
    assert_all_about(root, again.uploaded(), f"{NEWER}+{candidate}")
    assert_given_back(root, newer)
