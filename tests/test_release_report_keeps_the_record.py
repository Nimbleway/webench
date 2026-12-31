"""``webench release report`` keeps what the result says of its candidate: the tables it was compared with, and nothing
added to a record from before a field existed."""

import json
from pathlib import Path

import pytest

from tests.release_run_fakes import attempt, make_root, written
from tests.release_run_targets_fakes import RESULTS, StoredOutside
from tests.storage_fakes import MemoryStore
from tests.test_release_report_own_candidate import report_command
from tests.test_release_run_own_candidate import RESULT_FILES, result_files, uploads
from tests.test_release_run_tables_release import FIRST, NEWER, OTHERS, TablesRelease, recorded_over
from tests.test_release_run_upload import BUILT, RECORDS, assert_finished_upload
from webench.errors import StageMismatch


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return make_root(tmp_path)


def test_a_reported_release_is_refused_over_newer_tables_and_kept(root: Path) -> None:
    """Without its tables release the reported result would be given back, as one recorded before there was any."""
    store = MemoryStore()
    recorded_over(root, "passed", store, "half", "full")
    assert report_command(root, store) == 0
    result = written(root, "release_result.json")
    assert (result["result"], result["stages"]) == ("passed", ["pilot", "half", "full"])
    assert result["tables_release"] == FIRST

    held, uploaded = result_files(root), uploads(store)
    again = StoredOutside(store=store, baseline=TablesRelease(NEWER, OTHERS))
    with pytest.raises(StageMismatch, match="start a new --out"):
        attempt(root, again, results=RESULTS)
    assert (again.asked(), again.judge.scored) == ([], [])
    assert result_files(root) == held and uploads(store) == uploaded


def test_a_report_on_an_unchanged_result_recorded_without_its_candidate_keeps_it(root: Path) -> None:
    store, path = MemoryStore(), root / "out" / "release_result.json"
    recorded_over(root, "unchanged", store)
    recorded = json.loads(path.read_bytes())
    del recorded["unchanged_candidate"]
    path.write_text(json.dumps(recorded))

    assert report_command(root, store) == 0
    assert written(root, "release_result.json") == recorded
    assert written(root, "run_report.json")["gate"]["unchanged_against"] == "0.18.0"
    assert_finished_upload(root, StoredOutside(store=store).uploaded(), RECORDS | BUILT | set(RESULT_FILES))
