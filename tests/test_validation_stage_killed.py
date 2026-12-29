"""A stage writes its report, then its gate, then its outcome. One killed in between is not taken for finished, neither
by its own command nor by ``webench release run`` and ``release report`` when it was another candidate's."""

import contextlib
import json
import os
import shutil
from collections.abc import Callable, Iterator
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from tests.release_run_fakes import NEXT_DAY, PAIRS, Outside, ServedBaseline, attempt, make_root, written
from tests.release_run_targets_fakes import RESULTS, StoredOutside
from tests.storage_fakes import MemoryStore
from tests.test_release_report import stage
from tests.test_release_run_own_candidate import RESULT_FILES, other_candidate, recorded, report_again, run_again
from tests.test_release_run_own_pilot import assert_all_about, assert_given_back, pilot_of_another
from tests.test_release_run_upload import BUILT, PILOTED, RECORDS, assert_finished_upload
from tests.test_validation_final_failures import HALF, FailsForGood
from webench.errors import WebenchError

STAGES = "validation/stages"
killed_before_each_file = pytest.mark.parametrize(
    "before", ["gate.json", "outcome.json"], ids=["after its report", "after its gate"]
)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


@contextlib.contextmanager
def killed(root: Path, monkeypatch: pytest.MonkeyPatch, before: str) -> Iterator[None]:
    """The process in this block dies as it is about to put the stage's file ``before`` in place. The run's folder is
    left as it was at that moment, since a killed process cleans nothing up, but for its locks: a dead one's are taken
    over."""
    out, at_that_moment = root / "out", root / "killed"
    replace = os.replace

    def die(source: Any, target: Any) -> None:
        if Path(target).as_posix().endswith(f"{STAGES}/{before}"):
            shutil.copytree(out, at_that_moment, ignore=shutil.ignore_patterns("locks"))
            raise KeyboardInterrupt
        replace(source, target)

    with monkeypatch.context() as patched, pytest.raises(KeyboardInterrupt):
        patched.setattr(os, "replace", die)
        yield
    shutil.rmtree(out)
    at_that_moment.rename(out)


def files_of(root: Path, name: str) -> dict[str, bytes | None]:
    """The stage's report and gate; None for one that isn't there."""
    paths = {path: root / "out" / path for path in (f"{STAGES}/{name}/report.json", f"{STAGES}/{name}/gate.json")}
    return {path: file.read_bytes() if file.exists() else None for path, file in paths.items()}


@killed_before_each_file
def test_after_a_killed_pilot_of_another_candidate_the_results_own_is_piloted_again_from_its_stored_answers(
    root: Path, monkeypatch: pytest.MonkeyPatch, before: str
) -> None:
    store = MemoryStore()
    candidate = recorded(root, "passed", store)
    first, of_the_first = written(root, "release_result.json"), files_of(root, "pilot")
    with killed(root, monkeypatch, f"pilot/{before}"):
        pilot_of_another(root, monkeypatch, FailsForGood())
    assert files_of(root, "pilot") != of_the_first

    again = StoredOutside(day=NEXT_DAY, store=store)
    outcome = attempt(root, again, results=RESULTS)

    assert_all_about(root, again.uploaded(), str(candidate))
    assert (again.asked(), again.judge.scored, outcome.exit_code) == ([], [], 0)
    of_the_attempt = "budget_bound_usd"  # what this attempt could spend: nothing
    assert {**written(root, "release_result.json"), of_the_attempt: 0} == {**first, of_the_attempt: 0}
    assert_given_back(root, ServedBaseline())


def ended(act: Callable[[Path, StoredOutside], None], root: Path, outside: StoredOutside) -> str:
    """The result ``act`` ended in, or "refused"."""
    with contextlib.suppress(WebenchError):
        act(root, outside)
        return str(written(root, "release_result.json")["result"])
    return "refused"


def says_passed(uploaded: dict[str, bytes]) -> bool:
    return "index.json" in uploaded and json.loads(uploaded["release_result.json"])["result"] == "passed"


@killed_before_each_file
@pytest.mark.parametrize("name", ["full", "half"])
def test_a_release_with_every_stage_passed_isnt_passed_beside_a_file_of_another_candidates_killed_stage(
    root: Path, monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory, name: str, before: str
) -> None:
    """``release run`` and ``release report`` each on a copy of the folder and the uploads as the killed stage left
    them."""
    store = MemoryStore()
    recorded(root, "passed", store)
    for later in ("half", "full"):
        assert stage(root, later, Outside()).passed
    report_again(root, StoredOutside(store=store))
    assert says_passed(StoredOutside(store=store).uploaded())
    of_the_first, other = files_of(root, name), str(other_candidate(root, monkeypatch))
    with killed(root, monkeypatch, f"{name}/{before}"):
        stage(root, name, Outside(workers=FailsForGood(HALF, side="candidate")), candidate=other)
    assert files_of(root, name) != of_the_first

    results, misled = {}, []
    for act in (run_again, report_again):
        copied = shutil.copytree(root, tmp_path_factory.mktemp(act.__name__) / "root")
        outside = StoredOutside(store=deepcopy(store))
        results[act.__name__] = ended(act, copied, outside)
        uploaded = outside.uploaded()
        if says_passed(uploaded) and {path: uploaded.get(path) for path in of_the_first} != of_the_first:
            misled.append(act.__name__)
        assert outside.asked() == []
    assert set(results.values()) <= {"refused", "incomplete"}, results
    assert misled == []


@killed_before_each_file
def test_a_release_run_killed_in_its_first_pilot_is_finished_by_the_same_command(
    root: Path, monkeypatch: pytest.MonkeyPatch, before: str
) -> None:
    store = MemoryStore()
    first = StoredOutside(store=store)
    with killed(root, monkeypatch, f"pilot/{before}"):
        attempt(root, first, results=RESULTS)
    assert len(first.asked()) == PAIRS

    again = StoredOutside(day=NEXT_DAY, store=store)
    outcome = attempt(root, again, results=RESULTS)
    assert (outcome.result.result, again.asked(), again.judge.scored) == ("passed", [], [])
    assert_finished_upload(root, again.uploaded(), RECORDS | BUILT | PILOTED | set(RESULT_FILES))


def test_a_half_killed_on_its_first_attempt_is_finished_by_the_same_command(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore()
    recorded(root, "passed", store)
    with killed(root, monkeypatch, "half/outcome.json"):
        stage(root, "half", Outside())

    again = Outside(day=NEXT_DAY)
    half = stage(root, "half", again)
    assert (half.passed, half.unfinished, again.asked(), again.judge.scored) == (True, False, [], [])
    report_again(root, StoredOutside(store=store))
    result = written(root, "release_result.json")
    assert (result["result"], result["stages"]) == ("incomplete", ["pilot", "half"])
