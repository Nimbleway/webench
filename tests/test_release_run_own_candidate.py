"""A recorded release result counts only for the candidate it is about: one another build left in the folder is piloted
by the same command, and one whose folder holds another candidate's later stage is refused."""

import contextlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.release_run_fakes import (
    PAIRS,
    HookedWheels,
    Outside,
    ServedBaseline,
    attempt,
    golden_baseline,
    make_root,
    written,
)
from tests.release_run_targets_fakes import RESULTS, StoredOutside, planned
from tests.storage_fakes import MemoryStore
from tests.test_release_report import stage
from tests.test_release_run_refused import half_that_crashed
from tests.test_release_run_upload import BUILT, PILOTED, RECORDS, assert_finished_upload
from tests.test_validation_final_failures import FailsForGood
from tests.validation_fakes import FakeWorker, Workers
from webench.agent.wire import Job
from webench.api import release_report
from webench.api.router_build import build_tool_table
from webench.errors import CheckedModelsChanged, ReleaseInputsChanged, StageMismatch, WebenchError
from webench.hashing import sha256_hex
from webench.models import AgentConfig

BUILDER = "webench.api.release_build.build_tool_table"
COUNTS, OTHER_COUNTS = b'{"": [1, 1, 2, 1, 5]}', b'{"": [1, 1, 3, 1, 6]}'
RESULT_FILES = ("release_result.json", "run_report.json")
CANDIDATE_PAIRS = 16  # the pilot's 8 questions asked of the candidate side by two models


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


def changed_builder(root: Path, request: Any, store: Any = None) -> Any:
    """``build_tool_table`` after a change to its code: one count of the table it writes is another."""
    built = build_tool_table(root, request, store)
    table, record = request.out / "tool_table.json", request.out / "candidate.json"
    before = table.read_bytes()
    assert before.count(COUNTS) == 1
    table.write_bytes(before.replace(COUNTS, OTHER_COUNTS))
    record.write_text(record.read_text().replace(sha256_hex(before), sha256_hex(table.read_bytes())))
    return built


def interrupt() -> None:
    raise KeyboardInterrupt


def table_of(root: Path) -> Path:
    return root / "out" / "candidate" / "tool_table.json"


def result_files(root: Path) -> list[bytes | None]:
    paths = [root / "out" / name for name in RESULT_FILES]
    return [path.read_bytes() if path.exists() else None for path in paths]


def uploads(store: MemoryStore) -> tuple[dict[tuple[str, str], bytes], list[Any], list[Any]]:
    return dict(store.objects), list(store.written), list(store.deleted)


def baseline_of(verdict: str) -> ServedBaseline:
    """The baseline against which the first candidate is ``unchanged``, else another."""
    return golden_baseline() if verdict == "unchanged" else ServedBaseline()


def recorded(root: Path, verdict: str, store: MemoryStore) -> str | None:
    """A first release run that ends in ``verdict`` and is uploaded; the candidate its result names."""
    workers = FailsForGood(side="candidate") if verdict == "gate_failed" else Workers()
    outside = StoredOutside(store=store, baseline=baseline_of(verdict), workers=workers)
    result = attempt(root, outside, results=RESULTS).result
    assert result.result == verdict and COUNTS in table_of(root).read_bytes()
    return result.candidate_release


def assert_given_back(root: Path, baseline: ServedBaseline) -> None:
    """The same command once more gives the result the folder holds and asks nothing."""
    held, again = written(root, "release_result.json"), Outside(baseline=baseline)
    assert attempt(root, again).result.model_dump(mode="json") == held
    assert (again.started, again.scorers) == (0, 0)


@pytest.mark.parametrize(
    ("verdict", "asked"), [("passed", CANDIDATE_PAIRS), ("gate_failed", CANDIDATE_PAIRS), ("unchanged", PAIRS)]
)
def test_a_new_candidate_an_interrupted_run_built_is_piloted_by_the_same_command(
    root: Path, monkeypatch: pytest.MonkeyPatch, verdict: str, asked: int
) -> None:
    """The base's and alone's answers are shared. At ``gate_failed`` the earlier candidate failed s1 for good on both
    models: the new one is asked it."""
    store, baseline = MemoryStore(), baseline_of(verdict)
    earlier = recorded(root, verdict, store)
    monkeypatch.setattr(BUILDER, changed_builder)
    table_of(root).unlink()
    interrupted = StoredOutside(store=store, baseline=baseline, wheels=HookedWheels(interrupt))
    with pytest.raises(KeyboardInterrupt):
        attempt(root, interrupted, results=RESULTS)
    assert interrupted.asked() == [] and OTHER_COUNTS in table_of(root).read_bytes()

    again = StoredOutside(store=store, baseline=baseline)
    result = attempt(root, again, results=RESULTS).result

    of_candidate = {(name, question) for name, question in again.asked() if name.endswith("@candidate")}
    assert (len(of_candidate), len(again.asked())) == (CANDIDATE_PAIRS, asked)
    assert result.result == "passed" and result.candidate_release not in (None, earlier)
    built = again.wheels.last_tree()
    assert built["tool_table.json"] == table_of(root).read_bytes()
    assert json.loads(built["manifest.json"])["version"] == result.candidate_release
    assert written(root, "release_result.json")["candidate_release"] == result.candidate_release
    assert_finished_upload(root, again.uploaded(), RECORDS | BUILT | PILOTED | set(RESULT_FILES))
    assert_given_back(root, baseline)


@pytest.mark.parametrize(("verdict", "asked"), [("passed", CANDIDATE_PAIRS), ("unchanged", PAIRS)])
def test_a_new_candidate_a_dry_run_built_is_piloted_by_the_same_command(
    root: Path, monkeypatch: pytest.MonkeyPatch, verdict: str, asked: int
) -> None:
    store, baseline = MemoryStore(), baseline_of(verdict)
    earlier = recorded(root, verdict, store)
    held = result_files(root)
    monkeypatch.setattr(BUILDER, changed_builder)
    table_of(root).unlink()
    plan = planned(root, StoredOutside(store=store, baseline=baseline), results=RESULTS)
    assert plan.pilot is not None and plan.pilot.answers_to_make == asked
    assert result_files(root) == held and OTHER_COUNTS in table_of(root).read_bytes()

    again = StoredOutside(store=store, baseline=baseline)
    result = attempt(root, again, results=RESULTS).result

    assert len(again.asked()) == asked
    assert (result.result, result.candidate_release) == ("passed", plan.pilot.candidate_release)
    assert result.candidate_release != earlier
    assert_finished_upload(root, again.uploaded(), RECORDS | BUILT | PILOTED | set(RESULT_FILES))
    assert_given_back(root, baseline)


def test_a_new_candidate_a_dry_run_built_that_changes_nothing_is_unchanged_whatever_the_last_one_was(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The baseline ships what the changed builder makes, so the first candidate differs from it and the new doesn't."""
    baseline = golden_baseline(COUNTS, OTHER_COUNTS)
    assert attempt(root, Outside(baseline=baseline)).result.result == "passed"
    monkeypatch.setattr(BUILDER, changed_builder)
    table_of(root).unlink()
    assert planned(root, StoredOutside(baseline=baseline)).pilot is None

    again = Outside(baseline=baseline)
    result = attempt(root, again).result
    assert (result.result, result.candidate_release, result.stages) == ("unchanged", None, [])
    assert again.asked() == [] and written(root, "release_result.json")["result"] == "unchanged"


def test_a_run_interrupted_after_it_rebuilt_the_same_candidate_leaves_the_recorded_result_to_be_given_back(
    root: Path,
) -> None:
    """An empty cache makes the interrupted run build the candidate's wheel again, unless it gives the result back
    before that."""
    store = MemoryStore()
    recorded(root, "passed", store)
    held, made = result_files(root), table_of(root).read_bytes()
    table_of(root).unlink()
    interrupted = StoredOutside(store=store, wheels=HookedWheels(interrupt))
    with contextlib.suppress(KeyboardInterrupt):
        attempt(root, interrupted, results=RESULTS, cache=root / "empty-cache")
    assert interrupted.asked() == [] and table_of(root).read_bytes() == made

    again = StoredOutside(store=store)
    result = attempt(root, again, results=RESULTS).result
    assert (again.started, again.asked(), again.judge.scored) == (0, [], [])
    assert result.model_dump(mode="json") == json.loads(held[0] or b"")
    assert result_files(root) == held
    assert_finished_upload(root, again.uploaded(), RECORDS | BUILT | PILOTED | set(RESULT_FILES))


@pytest.mark.parametrize("wrote", [False, True], ids=["before the table", "after the table"])
@pytest.mark.parametrize("verdict", ["passed", "unchanged"])
def test_a_build_of_the_same_candidate_interrupted_midway_is_finished_and_the_result_stays_what_it_was(
    root: Path, monkeypatch: pytest.MonkeyPatch, verdict: str, wrote: bool
) -> None:
    store, baseline = MemoryStore(), baseline_of(verdict)
    recorded(root, verdict, store)
    first, made = written(root, "release_result.json"), table_of(root).read_bytes()

    def interrupted_builder(*args: Any) -> None:
        if wrote:
            build_tool_table(*args)
        interrupt()

    table_of(root).unlink()
    with monkeypatch.context() as patched, pytest.raises(KeyboardInterrupt):
        patched.setattr(BUILDER, interrupted_builder)
        attempt(root, StoredOutside(store=store, baseline=baseline), results=RESULTS)
    assert table_of(root).exists() == wrote

    again = StoredOutside(store=store, baseline=baseline)
    attempt(root, again, results=RESULTS)
    result = written(root, "release_result.json")
    assert (again.asked(), again.judge.scored) == ([], [])
    of_the_attempt = "budget_bound_usd"  # what this attempt could spend, nothing when it only finishes the build
    assert {**result, of_the_attempt: 0} == {**first, of_the_attempt: 0}
    assert table_of(root).read_bytes() == made
    assert_finished_upload(root, again.uploaded(), RECORDS | BUILT | set(RESULT_FILES))


def other_candidate(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The candidate folder the changed builder makes of the same inputs, built elsewhere."""
    with monkeypatch.context() as patched:
        patched.setattr(BUILDER, changed_builder)
        planned(root, StoredOutside(), out=root / "elsewhere")
    return root / "elsewhere" / "candidate"


def put_on_disk(root: Path, candidate: Path) -> None:
    shutil.rmtree(root / "out" / "candidate")
    shutil.copytree(candidate, root / "out" / "candidate")


def run_again(root: Path, outside: StoredOutside) -> None:
    attempt(root, outside, results=RESULTS)


def report_again(root: Path, outside: StoredOutside) -> None:
    release_report(root / "out", results=RESULTS, runtime=outside.runtime())


def assert_refused_leaving_everything(root: Path, store: MemoryStore, act: Callable[..., None]) -> None:
    """Refused, and refused again, with nothing asked or judged and both result files and the upload as they were."""
    held, uploaded = result_files(root), uploads(store)
    assert None not in held and uploaded[0]
    for _ in range(2):
        outside = StoredOutside(store=store)
        with pytest.raises(StageMismatch):
            act(root, outside)
        assert (outside.asked(), outside.judge.scored) == ([], [])
        assert result_files(root) == held
        assert uploads(store) == uploaded


@pytest.mark.parametrize("act", [run_again, report_again], ids=["run", "report"])
@pytest.mark.parametrize(
    ("ran_on", "on_disk"),
    [
        ({"half": "first"}, "new"),
        ({"half": "first", "full": "first"}, "new"),
        ({"half": "new"}, "first"),
        ({"half": "first", "full": "new"}, "first"),
        ({"half": "first", "full": "new"}, "new"),
    ],
    ids=["half", "half and full", "half of the new one", "full of the new one", "half of the first, full of the new"],
)
def test_a_later_stage_of_another_candidate_than_the_one_on_disk_is_refused_and_changes_nothing(
    root: Path, monkeypatch: pytest.MonkeyPatch, act: Callable[..., None], ran_on: dict[str, str], on_disk: str
) -> None:
    store = MemoryStore()
    recorded(root, "passed", store)
    first = shutil.copytree(root / "out" / "candidate", root / "first")
    folders = {"first": first, "new": other_candidate(root, monkeypatch)}
    for name, candidate in ran_on.items():
        stage(root, name, Outside(), candidate=str(folders[candidate]))
    if set(ran_on.values()) == {"first"}:
        report_again(root, StoredOutside(store=store))
        assert written(root, "release_result.json")["stages"] == ["pilot", *ran_on]
    put_on_disk(root, folders[on_disk])
    monkeypatch.setattr(BUILDER, changed_builder if on_disk == "new" else build_tool_table)
    on_disk_before = table_of(root).read_bytes()

    assert_refused_leaving_everything(root, store, act)
    assert table_of(root).read_bytes() == on_disk_before


@pytest.mark.parametrize("reported", [False, True], ids=["the pilot's result", "a result over half"])
def test_a_release_run_that_builds_another_candidate_than_half_ran_on_is_refused_and_changes_nothing(
    root: Path, monkeypatch: pytest.MonkeyPatch, reported: bool
) -> None:
    store = MemoryStore()
    recorded(root, "passed", store)
    stage(root, "half", Outside())
    if reported:
        report_again(root, StoredOutside(store=store))
    monkeypatch.setattr(BUILDER, changed_builder)
    table_of(root).unlink()
    assert_refused_leaving_everything(root, store, run_again)


@pytest.mark.parametrize(
    ("damage", "refused_for"),
    [(None, ReleaseInputsChanged), ("deleted", CheckedModelsChanged), ("changed", CheckedModelsChanged)],
    ids=["other models asked for", "a deleted table built again", "a changed table built again"],
)
def test_a_release_run_refused_for_changed_models_keeps_a_passed_result_and_its_upload(
    root: Path, damage: str | None, refused_for: type[WebenchError]
) -> None:
    """With the candidate damaged, the refused run builds it again before it finds the models another run fixed."""
    store = MemoryStore()
    recorded(root, "passed", store)
    half_that_crashed(root, models=["gpt-6.1-sol"])
    held, uploaded, made = result_files(root), uploads(store), table_of(root).read_bytes()
    if damage == "deleted":
        table_of(root).unlink()
    elif damage == "changed":
        table_of(root).write_bytes(made + b"\n")

    again = StoredOutside(store=store)
    with pytest.raises(refused_for, match="models|agent configs"):
        attempt(root, again, results=RESULTS, models=None if damage else ["gpt-6.1-sol"])

    assert (again.asked(), again.judge.scored) == ([], [])
    assert table_of(root).read_bytes() == made
    assert None not in held and result_files(root) == held and uploads(store) == uploaded


class InterruptedWorker(FakeWorker):
    """Ctrl-C at its first question."""

    async def send(self, job: Job) -> None:
        self.jobs.append(job)
        raise KeyboardInterrupt


class InterruptedWorkers(Workers):
    async def __call__(self, config: AgentConfig) -> FakeWorker:
        self.sessions[config.name] = InterruptedWorker()
        return self.sessions[config.name]


@pytest.mark.parametrize("before", ["nothing", "incomplete", "another candidate passed"])
def test_a_run_interrupted_while_its_pilot_asks_leaves_no_result_and_no_report(
    root: Path, monkeypatch: pytest.MonkeyPatch, before: str
) -> None:
    if before == "incomplete":
        assert attempt(root, Outside(), max_usd=0.10).result.result == before
    elif before == "another candidate passed":
        recorded(root, "passed", MemoryStore())
        put_on_disk(root, other_candidate(root, monkeypatch))
        monkeypatch.setattr(BUILDER, changed_builder)
    assert [held is None for held in result_files(root)] == [before == "nothing"] * 2

    interrupted = Outside(workers=InterruptedWorkers())
    with pytest.raises(KeyboardInterrupt):
        attempt(root, interrupted)
    assert interrupted.asked() and result_files(root) == [None, None]

    assert attempt(root, Outside()).result.result == "passed"
    assert None not in result_files(root)
