"""What ``--results`` receives: the whole folder once, its index last, and nothing from a refused run."""

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from tests.release_run_fakes import PAIRS, ServedBaseline, attempt, golden_baseline, make_root, stop_at_the_cap
from tests.release_run_targets_fakes import BUCKET, PREFIX, RESULTS, StoredOutside, add_an_untrainable_row
from tests.storage_fakes import MemoryStore, PutFailsStore
from tests.test_validation_commands import SETTINGS
from tests.test_validation_release import OneQuestionFails
from tests.validation_fakes import FakeWheels
from webench.errors import WebenchError

INDEX = "index.json"
RECORDS = {"release_run.json", "release_result.json"}
BUILT = {"candidate/candidate.json", "candidate/tool_table.json", "candidate/router_eval.json"}
PILOTED = {
    "validation/validation.json",
    "validation/responses.jsonl",
    "validation/stages/pilot/report.json",
    "validation/stages/pilot/gate.json",
    "validation/stages/pilot/outcome.json",
}
LEFTOVERS = ("candidate/.candidate.json.abc123", "validation/.report.json.1.tmp")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


def listed(index: bytes) -> set[str]:
    return {entry["name"] for entry in json.loads(index)["files"]}


def assert_finished_upload(root: Path, uploaded: dict[str, bytes], expected: set[str]) -> None:
    """``uploaded`` is the run's folder as it ended and an index of it, with no log, lock or leftover temp file."""
    assert set(uploaded) >= expected | {INDEX}
    files = {name: data for name, data in uploaded.items() if name != INDEX}
    assert listed(uploaded[INDEX]) == set(files)
    assert files == {name: (root / "out" / name).read_bytes() for name in files}
    parts = {part for name in files for part in name.split("/")}
    assert not [part for part in parts if part == "logs" or "lock" in part or part.startswith(".")]


def leave_temp_files(root: Path) -> None:
    """A first attempt the cap stopped, and what a crash while writing leaves beside its files."""
    stop_at_the_cap(root)
    for name in LEFTOVERS:
        (root / "out" / name).write_text("{")


def test_a_passed_run_uploads_its_folder_once_to_the_object_store_with_the_index_last(root: Path) -> None:
    leave_temp_files(root)
    outside = StoredOutside()
    assert attempt(root, outside, results=RESULTS).result.result == "passed"

    assert (root / "out" / "validation" / "logs" / "worker.log").exists()
    assert_finished_upload(root, outside.uploaded(), RECORDS | BUILT | PILOTED)
    assert outside.store.written[-1] == (BUCKET, f"{PREFIX}/{INDEX}")
    assert len([key for _, key in outside.store.written if key.endswith(INDEX)]) == 1
    assert len(outside.store.written) == len(set(outside.store.written))


def test_a_passed_run_uploads_its_folder_to_a_local_folder(root: Path) -> None:
    leave_temp_files(root)
    results = root / "results" / "r1"
    assert attempt(root, StoredOutside(), results=str(results)).result.result == "passed"
    uploaded = {path.relative_to(results).as_posix(): path for path in results.rglob("*") if path.is_file()}
    assert_finished_upload(
        root, {name: path.read_bytes() for name, path in uploaded.items()}, RECORDS | BUILT | PILOTED
    )


@pytest.mark.parametrize("verdict", ["gate_failed", "incomplete"])
def test_a_run_that_didnt_pass_is_uploaded_with_its_result_and_an_index(root: Path, verdict: str) -> None:
    outside = StoredOutside(workers=OneQuestionFails()) if verdict == "gate_failed" else StoredOutside()
    attempt(root, outside, results=RESULTS, max_usd=0.10 if verdict == "incomplete" else None)
    uploaded = outside.uploaded()
    assert_finished_upload(root, uploaded, RECORDS | BUILT | PILOTED)
    assert json.loads(uploaded["release_result.json"])["result"] == verdict


def test_an_unchanged_run_is_uploaded_with_an_index(root: Path) -> None:
    outside = StoredOutside(baseline=golden_baseline())
    attempt(root, outside, results=RESULTS)
    uploaded = outside.uploaded()
    assert_finished_upload(root, uploaded, RECORDS | BUILT)
    assert json.loads(uploaded["release_result.json"])["result"] == "unchanged"


def worker_pool_falls_over() -> None:
    raise RuntimeError("the worker pool fell over")


def last_run_uploaded(root: Path, store: MemoryStore) -> None:
    """An earlier attempt, stopped by its cap, uploaded to RESULTS."""
    attempt(root, StoredOutside(store=store), results=RESULTS, max_usd=0.10)
    assert (BUCKET, f"{PREFIX}/{INDEX}") in store.objects


@pytest.mark.parametrize("upload", ["works", "fails-too"])
def test_an_error_in_the_pilot_uploads_what_there_is_without_an_index_and_is_the_error_raised(
    root: Path, upload: str
) -> None:
    store = MemoryStore() if upload == "works" else PutFailsStore(f"{PREFIX}/release_run.json")
    outside = StoredOutside(store=store, on_start=worker_pool_falls_over)
    with pytest.raises(RuntimeError, match="the worker pool fell over"):
        attempt(root, outside, results=RESULTS)
    uploaded = outside.uploaded()
    assert INDEX not in uploaded and "release_result.json" not in uploaded
    if upload == "works":
        assert set(uploaded) >= BUILT | {"release_run.json", "validation/validation.json"}


def test_an_error_in_the_build_uploads_the_record_without_an_index(root: Path) -> None:
    add_an_untrainable_row(root)
    outside = StoredOutside()
    with pytest.raises(WebenchError, match="gamma"):
        attempt(root, outside, results=RESULTS)
    assert "release_run.json" in outside.uploaded()
    assert not {INDEX, "release_result.json"} & set(outside.uploaded())


def test_a_resume_that_raises_takes_away_the_last_uploads_index(root: Path) -> None:
    store = MemoryStore()
    last_run_uploaded(root, store)
    broken = StoredOutside(store=store, wheels=FakeWheels(reports="0.1.3"))
    with pytest.raises(WebenchError):
        attempt(root, broken, results=RESULTS, cache=root / "new-cache")
    assert len(broken.wheels.built) == 1
    assert INDEX not in broken.uploaded() and "release_run.json" in broken.uploaded()


@pytest.mark.parametrize("refusal", ["changed-input", "foreign-folder", "unknown-suite"])
def test_a_refused_run_leaves_the_last_upload_as_it_was(root: Path, refusal: str) -> None:
    store = MemoryStore()
    last_run_uploaded(root, store)
    over: dict[str, Any] = {}
    if refusal == "changed-input":
        (root / "agent_configs.toml").write_text(SETTINGS.replace("budget_usd = 0.36", "budget_usd = 0.30"))
    elif refusal == "foreign-folder":
        (root / "mine").mkdir()
        (root / "mine" / "notes.txt").write_text("mine")
        over = {"out": root / "mine"}
    else:
        over = {"suite": "no-such-suite"}
    before = dict(store.objects), list(store.written), list(store.deleted)
    with pytest.raises(WebenchError):
        attempt(root, StoredOutside(store=store), results=RESULTS, **over)
    assert (store.objects, store.written, store.deleted) == before


def test_a_run_refused_because_another_holds_the_folder_leaves_the_last_upload_as_it_was(root: Path) -> None:
    store = MemoryStore()
    last_run_uploaded(root, store)
    raised: list[BaseException] = []
    untouched: list[bool] = []

    def run_second() -> None:
        try:
            attempt(root, StoredOutside(store=store), results=RESULTS)
        except BaseException as error:
            raised.append(error)

    def meanwhile() -> None:
        before = dict(store.objects), list(store.written), list(store.deleted)
        thread = threading.Thread(target=run_second, daemon=True)
        thread.start()
        thread.join(timeout=20)
        untouched.append((store.objects, store.written, store.deleted) == before)

    outcome = attempt(root, StoredOutside(store=store, on_start=meanwhile), results=RESULTS)
    assert len(raised) == 1 and isinstance(raised[0], WebenchError)
    assert untouched == [True] and outcome.result.result == "passed"


@pytest.mark.parametrize(
    ("baseline", "verdict", "answers"),
    [(ServedBaseline(), "passed", PAIRS), (golden_baseline(), "unchanged", 0)],
    ids=["passed", "unchanged"],
)
def test_a_finished_run_whose_upload_failed_is_uploaded_by_the_same_command_with_no_paid_call(
    root: Path, baseline: ServedBaseline, verdict: str, answers: int
) -> None:
    failing = StoredOutside(store=PutFailsStore(f"{PREFIX}/release_result.json"), baseline=baseline)
    with pytest.raises(Exception, match=f"{PREFIX}/release_result.json"):
        attempt(root, failing, results=RESULTS)
    assert len(failing.asked()) == answers and INDEX not in failing.uploaded()

    again = StoredOutside(baseline=baseline)
    outcome = attempt(root, again, results=RESULTS)
    assert outcome.exit_code == 0 and outcome.result.result == verdict
    assert (again.started, again.scorers, again.wheels.built) == (0, 0, [])
    assert_finished_upload(root, again.uploaded(), RECORDS | BUILT)
