"""What a refused ``webench release report`` or ``release run`` says to do next is a step that works: a new ``--out``
once a later stage is about tables ``release run`` no longer builds over, the same command again otherwise."""

import re
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic_settings import get_subcommand

from tests.release_run_fakes import Outside, ServedBaseline, attempt, golden_baseline, make_root, snapshot
from tests.release_run_targets_fakes import RESULTS, StoredOutside
from tests.storage_fakes import MemoryStore
from tests.test_release_notes import LiveReportApi
from tests.test_release_report import stage
from tests.test_release_report_own_candidate import damage_file, reported_candidate
from tests.test_release_run_cli import ENV, release_run
from tests.test_release_run_errors import LiveApi
from tests.test_release_run_own_candidate import (
    BUILDER,
    COUNTS,
    changed_builder,
    other_candidate,
    put_on_disk,
    result_files,
    table_of,
    uploads,
)
from tests.test_release_run_tables_release import FIRST, NEWER, THE_CANDIDATES, TablesRelease, as_recorded_before
from webench.cli import commands
from webench.cli.settings import Webench
from webench.validation.candidate_build import id_in_release

NEW_OUT = "start a new --out"
RUN_AGAIN = "run `webench release run` again with the same options"
NEITHERS = golden_baseline(COUNTS, b'{"": [1, 1, 4, 1, 7]}').served
"""Tables that say what neither the first candidate nor the changed builder's does, so either is piloted over them."""


def tables(release: str) -> TablesRelease:
    return TablesRelease(release, NEITHERS)


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return make_root(tmp_path)


def recorded(root: Path, store: MemoryStore, *stages: str, baseline: ServedBaseline | None = None) -> None:
    """An uploaded release run over the first tables release, which passes unless ``baseline`` ships what the candidate
    says, then the later stages."""
    first = baseline or tables(FIRST)
    attempt(root, StoredOutside(store=store, baseline=first), results=RESULTS)
    for name in stages:
        assert stage(root, name, Outside(baseline=first)).passed


def report_command(root: Path, outside: StoredOutside) -> int:
    settings = Webench(_cli_parse_args=["release", "report", "--out", "out", "--results", RESULTS])
    return commands.dispatch(get_subcommand(settings), root, dict(ENV), api=LiveReportApi(outside))


def run_command(root: Path, outside: StoredOutside) -> int:
    return release_run(LiveApi(outside), root, "--results", RESULTS)  # type: ignore[arg-type]


Command = Callable[[Path, StoredOutside], int]


def refusal(
    root: Path,
    store: MemoryStore,
    capsys: pytest.CaptureFixture[str],
    *,
    command: Command = report_command,
    today: str = NEWER,
) -> str:
    """What ``command`` says when it is refused: exit code 2, nothing asked, the result and its upload as they were."""
    held, uploaded, outside = result_files(root), uploads(store), StoredOutside(store=store, baseline=tables(today))
    before = snapshot(root / "out")
    capsys.readouterr()
    assert command(root, outside) == 2
    assert outside.asked() == [] and None not in held
    assert result_files(root) == held and uploads(store) == uploaded
    assert command is run_command or snapshot(root / "out") == before
    return capsys.readouterr().err.replace(str(root), "")


def assert_says(said: str, step: str) -> None:
    """``said`` names ``step`` and not the other one."""
    assert [known for known in (NEW_OUT, RUN_AGAIN) if known in said] == [step], said


def another_candidate_on_disk(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The candidate the changed builder makes, in the folder of the one before, as ``release run`` builds it now."""
    put_on_disk(root, other_candidate(root, monkeypatch))
    monkeypatch.setattr(BUILDER, changed_builder)


@pytest.mark.parametrize("stages", [("half",), ("half", "full")], ids=["half", "half and full"])
@pytest.mark.parametrize("command", [report_command, run_command], ids=["report", "run"])
def test_a_pilot_and_a_later_stage_over_different_tables_need_a_new_out(
    root: Path, capsys: pytest.CaptureFixture[str], command: Command, stages: tuple[str, ...]
) -> None:
    """``release run`` gives back a result recorded without its tables release, so it meets the two builds too."""
    store = MemoryStore()
    recorded(root, store)
    if command is run_command:
        as_recorded_before(root)
    for name in stages:
        assert stage(root, name, Outside(baseline=tables(NEWER))).passed
    said = refusal(root, store, capsys, command=command)
    assert re.search(rf"half ran on {re.escape(NEWER)}\+\w+ .*the pilot on {re.escape(FIRST)}\+\w+ ", said)
    assert_says(said, NEW_OUT)


@pytest.mark.parametrize(
    ("name", "damage", "stages"),
    [
        ("tool_table.json", "deleted", ("half",)),
        ("tool_table.json", "changed", ("full",)),
        ("router_eval.json", "changed", ("half", "full")),
        ("candidate.json", "deleted", ("half",)),
    ],
    ids=["a table, half", "a table, only full", "the score, half and full", "candidate.json, half"],
)
def test_a_damaged_candidate_a_later_stage_ran_on_over_older_tables_needs_a_new_out(
    root: Path, capsys: pytest.CaptureFixture[str], name: str, damage: str, stages: tuple[str, ...]
) -> None:
    store = MemoryStore()
    recorded(root, store, *stages)
    damage_file(root / "out" / "candidate" / name, damage)
    said = refusal(root, store, capsys)
    assert name in said
    assert_says(said, NEW_OUT)


@pytest.mark.parametrize("verdict", ["passed", "unchanged"])
@pytest.mark.parametrize("stages", [("half",), ("full",)], ids=["half", "only full"])
def test_another_candidate_a_later_stage_ran_on_over_older_tables_needs_a_new_out(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stages: tuple[str, ...],
    verdict: str,
) -> None:
    store, first = MemoryStore(), TablesRelease(FIRST, THE_CANDIDATES) if verdict == "unchanged" else tables(FIRST)
    recorded(root, store, baseline=first)
    before = reported_candidate(root)
    another_candidate_on_disk(root, monkeypatch)
    [other] = {id_in_release(stage(root, name, Outside(baseline=first)).candidate_release) for name in stages}
    said = refusal(root, store, capsys)
    assert before != other and before in said and other in said
    assert_says(said, NEW_OUT)


@pytest.mark.parametrize(
    ("half_over", "today"),
    [(None, NEWER), (FIRST, FIRST), (NEWER, NEWER)],
    ids=["newer tables and no later stage", "half over the result's tables", "half over newer tables"],
)
@pytest.mark.parametrize("cause", ["a damaged file", "another candidate"])
def test_a_report_release_run_can_repair_still_says_to_run_it_again_and_that_works(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    cause: str,
    half_over: str | None,
    today: str,
) -> None:
    store = MemoryStore()
    recorded(root, store)
    if cause == "another candidate":
        another_candidate_on_disk(root, monkeypatch)
    if half_over is not None:
        assert stage(root, "half", Outside(baseline=tables(half_over))).passed
    if cause == "a damaged file":
        table_of(root).unlink()
    assert_says(refusal(root, store, capsys, today=today), RUN_AGAIN)

    ran = ["pilot"] if half_over is None else ["pilot", "half"]
    result = attempt(root, StoredOutside(store=store, baseline=tables(today)), results=RESULTS).result
    assert (result.result, result.stages) == ("passed" if half_over is None else "incomplete", ran)
    assert report_command(root, StoredOutside(store=store, baseline=tables(today))) == 1
    assert capsys.readouterr().err == ""


def test_a_report_beside_a_pilot_of_another_candidate_says_what_it_said(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """No later stage ran, so ``release run`` can pilot the result's own candidate again: no new ``--out`` is
    needed."""
    store = MemoryStore()
    recorded(root, store)
    ours = f"{FIRST}+{reported_candidate(root)}"
    candidate = str(other_candidate(root, monkeypatch))
    other = stage(root, "pilot", Outside(baseline=tables(FIRST)), candidate=candidate).candidate_release
    said = refusal(root, store, capsys, today=FIRST)
    assert f"pilot ran on {other} against 0.18.0, the pilot on {ours} against 0.18.0\n" in said
