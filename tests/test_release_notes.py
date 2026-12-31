"""The gate's notes in ``release_result.json``, over every stage the result covers, and on the terminal."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic_settings import get_subcommand

from tests.release_run_fakes import RELEASE, Outside, attempt, make_root, written
from tests.release_run_targets_fakes import StoredOutside
from tests.test_release_report import report, stage
from tests.test_release_run_cli import ENV, release_run
from tests.test_release_run_errors import LiveApi
from tests.test_validation_final_failures import HALF, FailsForGood
from tests.test_validation_notes_printed import DearerAndSlowerOnOneQuestion, printed_notes
from tests.test_validation_time_limit import SlowerOnOneQuestion
from tests.validation_fakes import Workers
from webench import api as real_api
from webench.cli import commands
from webench.cli.settings import Webench

TIME_LIMIT = "\n[validation.gate]\nmax_time_rise = 0.2\n"
"""One slow answer in 16 puts the summed time past it without showing it: the pilot passes without a note, and half and
full with one."""
BOTH_LIMITS = TIME_LIMIT + "max_cost_rise = 0.1\n"
"""Twice the cost on 16 questions is too few to show: half passes with a note on it, and full isn't shown."""
Command = Callable[[Path], int]


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return make_root(tmp_path)


class LiveReportApi(LiveApi):
    """``LiveApi`` whose release report is the real one too."""

    def release_report(self, out: Path, *, results: str | None = None) -> real_api.ReleaseRunOutcome:
        return real_api.release_report(out, results=results, runtime=self.outside.runtime())


def report_command(root: Path) -> int:
    settings = Webench(_cli_parse_args=["release", "report", "--out", "out"])
    return commands.dispatch(get_subcommand(settings), root, dict(ENV), api=LiveReportApi(StoredOutside()))


def run_command(root: Path) -> int:
    """The release run again; every answer it needs is there already."""
    outside = StoredOutside(workers=SlowerOnOneQuestion())
    code = release_run(LiveApi(outside), root)  # type: ignore[arg-type]
    assert outside.asked() == []
    return code


either_command = pytest.mark.parametrize("command", [report_command, run_command], ids=["report", "run"])


def piloted(root: Path, limits: str, workers: Workers) -> None:
    """A passed release run under ``limits``, whose gate noted nothing."""
    (root / "release.toml").write_text(RELEASE + limits)
    assert attempt(root, Outside(workers=workers)).result.result == "passed"
    assert gate_notes(root, "pilot") == []


def gate_notes(root: Path, name: str) -> list[str]:
    notes: list[str] = written(root, f"validation/stages/{name}/gate.json")["notes"]
    return notes


def notes_of_stages(root: Path, *names: str) -> list[str]:
    """What the result should hold: each stage has notes of its own."""
    assert [name for name in names if not gate_notes(root, name)] == []
    return [f"{name}: {note}" for name in names for note in gate_notes(root, name)]


@pytest.mark.parametrize("stages", [("half",), ("half", "full")], ids=["after half", "after full"])
def test_the_report_holds_and_prints_every_stages_notes_in_stage_order_each_with_its_stage(
    root: Path, capsys: pytest.CaptureFixture[str], stages: tuple[str, ...]
) -> None:
    piloted(root, TIME_LIMIT, SlowerOnOneQuestion())
    for name in stages:
        assert stage(root, name, Outside(workers=SlowerOnOneQuestion())).gate.passed
    capsys.readouterr()

    code = report_command(root)
    result, printed = written(root, "release_result.json"), capsys.readouterr().out
    assert (result["result"], code) == (("passed", 0) if "full" in stages else ("incomplete", 1))
    assert result["stages"] == ["pilot", *stages]
    assert result.get("notes", []) == notes_of_stages(root, *stages)
    assert printed_notes(printed) == result["notes"]


def half_failed(root: Path) -> None:
    """Half fails, as the candidate answers none of its new questions; those failures stand, so full fails too."""
    piloted(root, TIME_LIMIT, SlowerOnOneQuestion())
    assert not stage(root, "half", Outside(workers=FailsForGood(HALF, side="candidate"))).gate.passed
    assert not stage(root, "full", Outside(workers=SlowerOnOneQuestion())).gate.passed


def full_not_shown(root: Path) -> None:
    piloted(root, BOTH_LIMITS, DearerAndSlowerOnOneQuestion())
    assert stage(root, "half", Outside(workers=DearerAndSlowerOnOneQuestion())).gate.passed
    assert not stage(root, "full", Outside(workers=DearerAndSlowerOnOneQuestion())).gate.passed


@either_command
@pytest.mark.parametrize(("ran", "decided"), [(half_failed, "half"), (full_not_shown, "full")])
def test_the_notes_of_the_stages_that_didnt_decide_the_verdict_are_there_too(
    root: Path, command: Command, ran: Callable[[Path], None], decided: str
) -> None:
    ran(root)
    assert command(root) == 1
    result = written(root, "release_result.json")
    failures = written(root, f"validation/stages/{decided}/gate.json")["failures"]
    assert failures and (result["result"], result["failures"]) == ("gate_failed", failures)
    assert result.get("notes", []) == notes_of_stages(root, "half", "full")


@pytest.mark.parametrize(
    ("limits", "workers", "half_workers", "passed"),
    [
        (TIME_LIMIT, SlowerOnOneQuestion(), SlowerOnOneQuestion(), True),
        (TIME_LIMIT, SlowerOnOneQuestion(), Workers(by_side={"candidate": {"ok": False}}), False),
        (BOTH_LIMITS, DearerAndSlowerOnOneQuestion(), DearerAndSlowerOnOneQuestion(), True),
    ],
    ids=["half passed with one note", "half failed with notes", "half passed with several notes"],
)
def test_a_release_run_where_half_ran_stores_and_prints_halfs_notes(
    root: Path, capsys: pytest.CaptureFixture[str], limits: str, workers: Workers, half_workers: Workers, passed: bool
) -> None:
    piloted(root, limits, workers)
    assert stage(root, "half", Outside(workers=half_workers)).gate.passed == passed
    capsys.readouterr()

    assert run_command(root) == 1
    result, printed = written(root, "release_result.json"), capsys.readouterr().out
    assert result["stages"] == ["pilot", "half"]
    assert result.get("notes", []) == notes_of_stages(root, "half")
    assert printed_notes(printed) == result["notes"]


@pytest.mark.parametrize(("command", "said"), [(report_command, "incomplete"), (run_command, "passed")])
def test_a_result_without_notes_leaves_the_field_out_and_prints_no_note_line(
    root: Path, capsys: pytest.CaptureFixture[str], command: Command, said: str
) -> None:
    piloted(root, TIME_LIMIT, SlowerOnOneQuestion())
    capsys.readouterr()
    command(root)
    printed = capsys.readouterr().out.replace(str(root), "").lower()
    assert said in printed and "note:" not in printed
    assert "notes" not in written(root, "release_result.json")


@either_command
@pytest.mark.parametrize("stages", [(), ("half",)], ids=["pilot alone", "half ran"])
def test_a_result_written_before_the_notes_field_still_loads(
    root: Path, command: Command, stages: tuple[str, ...]
) -> None:
    piloted(root, TIME_LIMIT, SlowerOnOneQuestion())
    for name in stages:
        stage(root, name, Outside(workers=SlowerOnOneQuestion()))
        report(root, Outside())
    path = root / "out" / "release_result.json"
    old: dict[str, Any] = json.loads(path.read_bytes())
    old.pop("notes", None)
    path.write_text(json.dumps(old))

    assert command(root) == (0 if command is run_command and not stages else 1)
    result = written(root, "release_result.json")
    assert result["stages"] == ["pilot", *stages]
    assert result.get("notes", []) == notes_of_stages(root, *stages)
