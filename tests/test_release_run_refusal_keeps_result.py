"""A ``webench release run`` refused before it asks a question costs nothing: the result, its report and the upload stay
as they were, whatever the refusal is for. One that fails once it has asked leaves no result."""

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path

import pytest

from tests.fixtures import FakeClock
from tests.release_run_fakes import NEXT_DAY, Outside, ServedBaseline, attempt, make_root, written
from tests.release_run_targets_fakes import (
    METHOD_TABLE,
    RESULTS,
    FullBaseline,
    StoredOutside,
    boards_of,
    make_full_root,
)
from tests.storage_fakes import MemoryStore
from tests.test_release_report import stage
from tests.test_release_report_own_candidate import damage_file
from tests.test_release_run_own_candidate import RESULT_FILES, result_files, uploads
from tests.test_release_run_recovery import RewritesABoard
from tests.test_release_run_tables_release import NEWER, OTHERS, TablesRelease, first_tables, recorded_over
from tests.test_release_run_upload import BUILT, PILOTED, RECORDS, assert_finished_upload
from tests.validation_fakes import FakeWorker, Workers
from webench.errors import CorruptRecord, LockHeld, ReleaseInputsChanged, StageMismatch, StagesOutOfOrder, WebenchError
from webench.models import AgentConfig
from webench.store import JUDGE_OWNER, RUN_OWNER, FileLock


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


def assert_report_is_about_the_result(root: Path) -> None:
    """Every stage the report points to ran on the candidate release the result names."""
    result, report = (written(root, name) for name in RESULT_FILES)
    ran_on = [written(root, entry["outcome"])["candidate_release"] for entry in report["validation"]]
    assert ran_on == [result["candidate_release"]] * len(result["stages"])


def assert_refused(root: Path, store: MemoryStore, baseline: ServedBaseline, reason: type[WebenchError]) -> None:
    """Refused for ``reason``, and refused again, with nothing asked or judged and the result, the report and the
    upload byte for byte as they were."""
    held, uploaded = result_files(root), uploads(store)
    assert None not in held and "index.json" in StoredOutside(store=store).uploaded()
    for _ in range(2):
        again = StoredOutside(day=NEXT_DAY, store=store, baseline=baseline)
        with pytest.raises(reason):
            attempt(root, again, results=RESULTS)
        assert (again.asked(), again.judge.scored) == ([], [])
        assert result_files(root) == held
        assert uploads(store) == uploaded
        assert_report_is_about_the_result(root)


@pytest.mark.parametrize("verdict", ["passed", "gate_failed", "unchanged"])
def test_full_without_half_over_newer_tables_than_the_results_is_refused_and_keeps_the_result(
    root: Path, verdict: str
) -> None:
    store, newer = MemoryStore(), TablesRelease(NEWER, OTHERS)
    recorded_over(root, verdict, store)
    assert stage(root, "full", Outside(baseline=newer)).passed
    assert_refused(root, store, newer, StagesOutOfOrder)


@pytest.mark.parametrize(
    ("verdict", "name", "damage"),
    [
        ("passed", "tool_table.json", "deleted"),
        ("passed", "tool_table.json", "changed"),
        ("passed", "router_eval.json", "deleted"),
        ("passed", "candidate.json", "deleted"),
        ("gate_failed", "tool_table.json", "deleted"),
    ],
)
def test_full_without_half_beside_a_damaged_candidate_file_is_refused_and_keeps_the_result(
    root: Path, verdict: str, name: str, damage: str
) -> None:
    store, tables = MemoryStore(), first_tables(verdict)
    recorded_over(root, verdict, store)
    full = stage(root, "full", Outside(baseline=tables))
    failed = 2 if verdict == "gate_failed" else 0  # the pilot's question both models failed for good: it stands
    assert (full.failed, full.unfinished, full.passed) == (failed, False, not failed)
    damage_file(root / "out" / "candidate" / name, damage)
    assert_refused(root, store, tables, StagesOutOfOrder)


def test_the_half_a_refused_release_run_asks_for_makes_it_pass(root: Path) -> None:
    store, newer = MemoryStore(), TablesRelease(NEWER, OTHERS)
    recorded_over(root, "passed", store)
    stage(root, "full", Outside(baseline=newer))
    with pytest.raises(StagesOutOfOrder, match="run webench validate half first"):
        attempt(root, StoredOutside(store=store, baseline=newer), results=RESULTS)
    assert None not in result_files(root)

    assert stage(root, "half", Outside(baseline=newer)).passed
    again = StoredOutside(store=store, baseline=newer)
    result = attempt(root, again, results=RESULTS).result
    assert (result.result, result.stages, again.asked()) == ("passed", ["pilot", "half", "full"], [])
    assert_finished_upload(root, again.uploaded(), RECORDS | BUILT | PILOTED | set(RESULT_FILES))


def test_a_validation_folder_another_command_is_writing_is_refused_and_keeps_the_result(root: Path) -> None:
    store = MemoryStore()
    recorded_over(root, "passed", store)
    with FileLock(root / "out" / "validation" / "responses.jsonl", owner=RUN_OWNER, clock=FakeClock()):
        assert_refused(root, store, TablesRelease(NEWER, OTHERS), LockHeld)


def test_a_later_stages_outcome_that_cant_be_read_is_refused_and_keeps_the_result(root: Path) -> None:
    store = MemoryStore()
    recorded_over(root, "passed", store, "half")
    (root / "out" / "validation" / "stages" / "half" / "outcome.json").write_bytes(b'{"schema_version": 1, "sta')
    damage_file(root / "out" / "candidate" / "tool_table.json", "deleted")
    assert_refused(root, store, first_tables("passed"), CorruptRecord)


def test_an_input_that_changes_after_it_was_checked_is_refused_and_keeps_the_result(tmp_path: Path) -> None:
    root, store = make_full_root(tmp_path), MemoryStore()
    first = StoredOutside(store=store, baseline=FullBaseline())
    assert attempt(root, first, results=RESULTS, boards=boards_of(root)).result.result == "passed"
    damage_file(root / "out" / "candidate" / METHOD_TABLE, "deleted")

    board = root / "boards" / "search.json"
    checked, held, uploaded = board.read_bytes(), result_files(root), uploads(store)
    again = StoredOutside(store=store, baseline=RewritesABoard(board))
    with pytest.raises(ReleaseInputsChanged, match="boards"):
        attempt(root, again, results=RESULTS, boards=boards_of(root))
    assert board.read_bytes() != checked and again.asked() == [] and None not in held
    assert result_files(root) == held and uploads(store) == uploaded


@pytest.mark.parametrize("stages", [("full",), ("half", "full")], ids=["only full", "half and full"])
def test_newer_tables_than_full_ran_over_are_refused_as_another_build_and_keep_the_result(
    root: Path, stages: tuple[str, ...]
) -> None:
    """Half over today's tables wouldn't help: full is about the older ones."""
    store = MemoryStore()
    recorded_over(root, "passed", store, *stages)
    assert_refused(root, store, TablesRelease(NEWER, OTHERS), StageMismatch)


class WontClose(FakeWorker):
    """A worker that answers, then fails to stop."""

    async def close(self) -> None:
        raise RuntimeError("the worker won't stop")


class WontCloseWorkers(Workers):
    async def __call__(self, config: AgentConfig) -> FakeWorker:
        self.sessions[config.name] = WontClose()
        return self.sessions[config.name]


@contextmanager
def a_worker_that_wont_stop(root: Path, outside: StoredOutside) -> Iterator[None]:
    outside.workers = WontCloseWorkers()
    yield


@contextmanager
def verdicts_another_judge_is_writing(root: Path, outside: StoredOutside) -> Iterator[None]:
    [verdicts] = (root / "out" / "validation" / "verdicts").glob("*.jsonl")
    with FileLock(verdicts, owner=JUDGE_OWNER, clock=FakeClock()):
        yield


@pytest.mark.parametrize(
    ("trouble", "error"),
    [(a_worker_that_wont_stop, RuntimeError), (verdicts_another_judge_is_writing, LockHeld)],
    ids=["an unexpected error", "a refusal's own error"],
)
def test_an_error_after_the_first_question_removes_the_result_and_uploads_without_an_index(
    root: Path, trouble: Callable[[Path, StoredOutside], AbstractContextManager[None]], error: type[Exception]
) -> None:
    store = MemoryStore()
    recorded_over(root, "passed", store)
    again = StoredOutside(store=store, baseline=TablesRelease(NEWER, OTHERS))
    with trouble(root, again), pytest.raises(error):
        attempt(root, again, results=RESULTS)

    assert again.asked() and result_files(root) == [None, None]
    assert not {"index.json", *RESULT_FILES} & set(again.uploaded())
    assert "validation/responses.jsonl" in again.uploaded()
