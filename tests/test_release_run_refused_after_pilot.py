"""A ``webench release run`` refused once its pilot has ended has cost nothing when that pilot asked no question: the
result, its report and the upload stay as they were. When it asked one, they are out of date and go."""

from pathlib import Path

import pytest

from tests.release_run_fakes import NEXT_DAY, Outside, attempt, make_root
from tests.release_run_targets_fakes import RESULTS, StoredOutside
from tests.storage_fakes import MemoryStore
from tests.test_release_report import stage
from tests.test_release_report_own_candidate import damage_file
from tests.test_release_run_own_candidate import RESULT_FILES, result_files, uploads
from tests.test_release_run_refusal_keeps_result import assert_refused
from tests.test_release_run_tables_release import NEWER, OTHERS, TablesRelease, first_tables, recorded_over
from tests.test_validation_final_failures import CANDIDATE, CONNECTION_LOST, Scripted
from webench.errors import CorruptRecord, RunReportSourceMissing, WebenchError

HALF = Path("out") / "validation" / "stages" / "half"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


@pytest.mark.parametrize(
    ("of_half", "damage", "of_candidate", "reason"),
    [
        ("gate.json", "deleted", "tool_table.json", RunReportSourceMissing),
        ("report.json", "deleted", "router_eval.json", RunReportSourceMissing),
        ("gate.json", "cut short", "candidate.json", CorruptRecord),
    ],
    ids=["half's gate deleted", "half's report deleted", "half's gate cut short"],
)
def test_a_run_refused_for_a_file_of_half_after_its_pilot_asked_nothing_keeps_the_result(
    root: Path, of_half: str, damage: str, of_candidate: str, reason: type[WebenchError]
) -> None:
    """The deleted file of the candidate is what makes the run plan its pilot again."""
    store = MemoryStore()
    recorded_over(root, "passed", store, "half")
    if damage == "deleted":
        damage_file(root / HALF / of_half, damage)
    else:
        (root / HALF / of_half).write_bytes(b'{"schema_version": 1, "sta')
    damage_file(root / "out" / "candidate" / of_candidate, "deleted")
    assert_refused(root, store, first_tables("passed"), reason)


@pytest.mark.parametrize("of_half", ["gate.json", "report.json"])
def test_a_run_over_newer_tables_refused_for_a_file_of_half_after_its_pilot_asked_nothing_keeps_the_result(
    root: Path, of_half: str
) -> None:
    """Half asked the pilot's questions over the newer tables too, so the pilot over them has every answer."""
    store, newer = MemoryStore(), TablesRelease(NEWER, OTHERS)
    recorded_over(root, "passed", store)
    assert stage(root, "half", Outside(baseline=newer)).passed
    damage_file(root / HALF / of_half, "deleted")
    held, uploaded = result_files(root), uploads(store)
    assert None not in held and "index.json" in StoredOutside(store=store).uploaded()

    for _ in range(2):
        again = StoredOutside(day=NEXT_DAY, store=store, baseline=newer)
        with pytest.raises(RunReportSourceMissing, match=of_half):
            attempt(root, again, results=RESULTS)
        assert (again.asked(), again.judge.scored) == ([], [])
        assert result_files(root) == held
        assert uploads(store) == uploaded


def test_a_run_refused_for_a_file_of_half_after_its_pilot_asked_a_question_leaves_no_result(root: Path) -> None:
    store, newer = MemoryStore(), TablesRelease(NEWER, OTHERS)
    recorded_over(root, "passed", store)
    lost_one = Scripted({CANDIDATE: {"s1": CONNECTION_LOST}})
    assert stage(root, "half", Outside(baseline=newer, workers=lost_one)).lost == 1
    damage_file(root / HALF / "gate.json", "deleted")

    again = StoredOutside(store=store, baseline=newer)
    with pytest.raises(RunReportSourceMissing, match=r"gate\.json"):
        attempt(root, again, results=RESULTS)

    assert again.asked() == [(CANDIDATE, "s1")]
    assert result_files(root) == [None, None]
    assert not {"index.json", *RESULT_FILES} & set(again.uploaded())
