"""What becomes of a release result when answers failed for good: it is held to the released tables of today, its pilot
is made again from the stored answers alone, and its count of them is over every stage it covers."""

from pathlib import Path

import pytest

from tests.release_run_fakes import NEXT_DAY, Outside, attempt, make_root, written
from tests.release_run_targets_fakes import RESULTS, StoredOutside
from tests.storage_fakes import MemoryStore
from tests.test_release_report import report, stage
from tests.test_release_run_missing_key import NoModelKey
from tests.test_release_run_own_candidate import recorded
from tests.test_release_run_own_pilot import assert_all_about, pilot_of_another
from tests.test_release_run_tables_release import (
    FIRST,
    NEWER,
    OTHERS,
    TablesRelease,
    as_recorded_before,
    of_the_builds,
    recorded_over,
)
from tests.test_validation_final_failures import ALONE, EMPTY_TWICE, FailsForGood, Scripted
from tests.validation_fakes import Workers


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


def test_a_failed_gate_recorded_without_its_tables_is_checked_again_over_newer_ones_as_in_a_fresh_folder(
    root: Path,
) -> None:
    store, newer = MemoryStore(), TablesRelease(NEWER, OTHERS)
    recorded_over(root, "gate_failed", store)
    as_recorded_before(root)
    assert "tables_release" not in written(root, "release_result.json")

    again, fresh = StoredOutside(store=store, baseline=newer), StoredOutside(baseline=newer)
    result = attempt(root, again, results=RESULTS, cache=root / "again-cache").result
    expected = attempt(root, fresh, out=root / "fresh", cache=root / "fresh-cache").result

    assert of_the_builds(again) == of_the_builds(fresh)
    assert (result.result, expected.result) == ("passed", "passed")
    assert (result.candidate_release, result.tables_release) == (expected.candidate_release, NEWER)


def test_a_failed_gate_is_recorded_with_the_tables_release_it_was_checked_over(root: Path) -> None:
    recorded_over(root, "gate_failed", MemoryStore())
    recorded_first = written(root, "release_result.json")
    failing = Outside(baseline=TablesRelease(NEWER, OTHERS), workers=FailsForGood(side="candidate"))
    attempt(root, failing)
    recorded_then = written(root, "release_result.json")
    found = [(result["result"], result.get("tables_release")) for result in (recorded_first, recorded_then)]
    assert found == [("gate_failed", FIRST), ("gate_failed", NEWER)]


def test_after_a_pilot_of_another_candidate_a_run_that_failed_its_gate_is_piloted_again_with_no_model_key(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore()
    candidate = recorded(root, "gate_failed", store)
    assert pilot_of_another(root, monkeypatch, Workers()).passed

    again = NoModelKey(day=NEXT_DAY, store=store)
    outcome = attempt(root, again, results=RESULTS)

    assert (outcome.exit_code, again.asked(), again.judge.scored) == (1, [], [])
    assert_all_about(root, again.uploaded(), str(candidate), "gate_failed")


def test_a_result_over_several_stages_counts_each_failed_answer_of_theirs_once(root: Path) -> None:
    """The pilot fails one question and half one it adds. Full adds none, and holds both."""
    with (root / "release.toml").open("a") as release:
        release.write("\n[validation.gate]\nmin_answered = 0.85\nmin_judged = 0.85\n")
    pilot = attempt(root, Outside(workers=Scripted({ALONE: {"s1": EMPTY_TWICE}}))).result
    assert (pilot.result, pilot.failed) == ("passed", 1)
    assert stage(root, "half", Outside(workers=Scripted({ALONE: {"s3": EMPTY_TWICE}}))).passed
    assert stage(root, "full", Outside()).passed
    result = report(root, Outside())
    assert (result["result"], result["stages"], result["failed"]) == ("passed", ["pilot", "half", "full"], 2)
