"""``webench release report`` speaks only about the candidate its folder holds: when that isn't the one the result is
about, or a file of it isn't the one candidate.json records, it is refused and changes nothing."""

from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic_settings import get_subcommand

from tests.release_run_fakes import HookedWheels, Outside, ServedBaseline, attempt, make_root, snapshot, written
from tests.release_run_targets_fakes import (
    METHOD_TABLE,
    RESULTS,
    FullBaseline,
    StoredOutside,
    boards_of,
    make_full_root,
    planned,
)
from tests.storage_fakes import MemoryStore
from tests.test_release_notes import LiveReportApi
from tests.test_release_report import stage
from tests.test_release_run_cli import ENV
from tests.test_release_run_own_candidate import (
    BUILDER,
    OTHER_COUNTS,
    RESULT_FILES,
    baseline_of,
    changed_builder,
    interrupt,
    recorded,
    result_files,
    table_of,
    uploads,
)
from tests.test_release_run_upload import BUILT, RECORDS, assert_finished_upload
from webench.cli import commands
from webench.cli.settings import Webench
from webench.validation.candidate_build import id_in_release


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return make_root(tmp_path)


def report_command(root: Path, store: MemoryStore) -> int:
    settings = Webench(_cli_parse_args=["release", "report", "--out", "out", "--results", RESULTS])
    return commands.dispatch(get_subcommand(settings), root, dict(ENV), api=LiveReportApi(StoredOutside(store=store)))


def assert_report_refused(
    root: Path, store: MemoryStore, capsys: pytest.CaptureFixture[str], names: tuple[str, ...]
) -> None:
    """Exit code 2, saying ``names`` and the command to run, with every file of the folder and the upload as it was."""
    before, uploaded = snapshot(root / "out"), uploads(store)
    assert None not in result_files(root) and uploaded[0]
    capsys.readouterr()
    assert report_command(root, store) == 2
    assert snapshot(root / "out") == before and uploads(store) == uploaded
    said = capsys.readouterr().err.replace(str(root), "")
    assert [name for name in (*names, "webench release run") if name not in said] == [] and "Traceback" not in said


def reported_candidate(root: Path) -> str:
    """The id of the candidate the folder's result is about."""
    result = written(root, "release_result.json")
    return str(result.get("unchanged_candidate") or id_in_release(result["candidate_release"]))


def dry_run(root: Path, baseline: ServedBaseline) -> None:
    planned(root, StoredOutside(baseline=baseline))


def interrupted_run(root: Path, baseline: ServedBaseline) -> None:
    with pytest.raises(KeyboardInterrupt):
        attempt(root, StoredOutside(baseline=baseline, wheels=HookedWheels(interrupt)))


def leave_another_candidate(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    baseline: ServedBaseline,
    left_by: Callable[[Path, ServedBaseline], None] = dry_run,
) -> str:
    """The changed builder's candidate, which a release run that asked nothing leaves in the folder; its id."""
    monkeypatch.setattr(BUILDER, changed_builder)
    elsewhere = planned(root, Outside(baseline=baseline), out=root / "elsewhere", cache=root / "elsewhere-cache")
    assert elsewhere.pilot is not None
    table_of(root).unlink()
    left_by(root, baseline)
    assert OTHER_COUNTS in table_of(root).read_bytes()
    return id_in_release(elsewhere.pilot.candidate_release)


@pytest.mark.parametrize("left_by", [dry_run, interrupted_run], ids=["dry run", "interrupted run"])
@pytest.mark.parametrize("verdict", ["passed", "gate_failed", "unchanged"])
def test_a_report_on_a_result_about_another_candidate_than_the_one_on_disk_is_refused_and_changes_nothing(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    verdict: str,
    left_by: Callable[[Path, ServedBaseline], None],
) -> None:
    store = MemoryStore()
    recorded(root, verdict, store)
    first = reported_candidate(root)
    new = leave_another_candidate(root, monkeypatch, baseline_of(verdict), left_by)
    assert first != new
    assert_report_refused(root, store, capsys, (first, new))


@pytest.mark.parametrize("verdict", ["passed", "unchanged"])
def test_a_report_after_half_ran_on_the_candidate_on_disk_is_refused_while_the_result_is_about_the_one_before(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], verdict: str
) -> None:
    store, baseline = MemoryStore(), baseline_of(verdict)
    recorded(root, verdict, store)
    first = reported_candidate(root)
    new = leave_another_candidate(root, monkeypatch, baseline)
    assert id_in_release(stage(root, "half", Outside(baseline=baseline)).candidate_release) == new
    assert_report_refused(root, store, capsys, (first, new))


def damage_file(path: Path, damage: str) -> None:
    if damage == "deleted":
        path.unlink()
    else:
        path.write_bytes(path.read_bytes() + b"\n")


@pytest.mark.parametrize("damage", ["deleted", "changed"])
@pytest.mark.parametrize(
    ("verdict", "stages"),
    [("passed", ()), ("unchanged", ()), ("passed", ("half", "full"))],
    ids=["a passed pilot", "unchanged", "every stage passed"],
)
def test_a_report_with_a_missing_or_changed_table_is_refused_and_names_it(
    root: Path, capsys: pytest.CaptureFixture[str], verdict: str, stages: tuple[str, ...], damage: str
) -> None:
    store = MemoryStore()
    recorded(root, verdict, store)
    for name in stages:
        stage(root, name, Outside())
    if stages:
        assert report_command(root, store) == 0
    damage_file(table_of(root), damage)
    assert_report_refused(root, store, capsys, ("tool_table.json",))


@pytest.mark.parametrize(
    ("name", "damage"),
    [("router_eval.json", "deleted"), ("router_eval.json", "changed"), ("candidate.json", "deleted")],
)
def test_a_report_without_the_recorded_score_or_the_candidates_record_is_refused_and_names_it(
    root: Path, capsys: pytest.CaptureFixture[str], name: str, damage: str
) -> None:
    store = MemoryStore()
    recorded(root, "passed", store)
    damage_file(root / "out" / "candidate" / name, damage)
    assert_report_refused(root, store, capsys, (name,))


@pytest.mark.parametrize("damage", ["deleted", "changed"])
def test_a_report_checks_every_file_the_candidate_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], damage: str
) -> None:
    monkeypatch.chdir(tmp_path)
    root, store = make_full_root(tmp_path), MemoryStore()
    outside = StoredOutside(store=store, baseline=FullBaseline())
    assert attempt(root, outside, results=RESULTS, boards=boards_of(root)).result.result == "passed"
    damage_file(root / "out" / "candidate" / METHOD_TABLE, damage)
    assert_report_refused(root, store, capsys, (METHOD_TABLE,))


@pytest.mark.parametrize("cause", ["another candidate", "a deleted table"])
def test_the_release_run_a_refused_report_asks_for_makes_the_report_work_again(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], cause: str
) -> None:
    store = MemoryStore()
    recorded(root, "passed", store)
    candidate = reported_candidate(root)
    if cause == "another candidate":
        candidate = leave_another_candidate(root, monkeypatch, ServedBaseline())
    else:
        table_of(root).unlink()
    assert_report_refused(root, store, capsys, ())

    assert attempt(root, StoredOutside(store=store), results=RESULTS).result.result == "passed"
    assert report_command(root, store) == 1
    result = written(root, "release_result.json")
    assert (result["result"], result["stages"]) == ("incomplete", ["pilot"])
    assert reported_candidate(root) == candidate


@pytest.mark.parametrize("built", ["as the run left it", "again by a dry run"])
@pytest.mark.parametrize(
    ("verdict", "stages", "reported", "code"),
    [
        ("passed", (), "incomplete", 1),
        ("gate_failed", (), "gate_failed", 1),
        ("unchanged", (), "unchanged", 0),
        ("passed", ("half",), "incomplete", 1),
        ("passed", ("half", "full"), "passed", 0),
    ],
    ids=["passed pilot", "failed pilot", "unchanged", "half passed", "every stage passed"],
)
def test_a_report_on_the_candidate_the_result_is_about_keeps_its_result_exit_code_and_upload(
    root: Path, verdict: str, stages: tuple[str, ...], reported: str, code: int, built: str
) -> None:
    store, baseline = MemoryStore(), baseline_of(verdict)
    recorded(root, verdict, store)
    candidate = reported_candidate(root)
    for name in stages:
        stage(root, name, Outside(baseline=baseline))
    if built == "again by a dry run":
        table_of(root).unlink()
        dry_run(root, baseline)

    assert report_command(root, store) == code
    result = written(root, "release_result.json")
    assert (result["result"], result["stages"]) == (reported, [] if verdict == "unchanged" else ["pilot", *stages])
    assert reported_candidate(root) == candidate
    assert_finished_upload(root, StoredOutside(store=store).uploaded(), RECORDS | BUILT | set(RESULT_FILES))
