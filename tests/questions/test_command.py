"""``webench questions``: what it stores, writes and prints, and the flags and files it refuses."""

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import prompt
from tests.questions.helpers import (
    BUDGET,
    LIGHTHOUSE,
    LIGHTHOUSE_REWORDED,
    ROOT,
    TABLE,
    question_file,
    run_folder,
    webench,
)
from tests.v2_root import install_v2
from webench.api import questions as questions_api
from webench.api.questions import QuestionSelection, check_questions
from webench.cli import __main__ as cli
from webench.cli.settings import Webench
from webench.errors import ReportOverwritesInput
from webench.hashing import file_sha256
from webench.questions.matching import CLOSE, FEED_QUESTIONS, SIMILAR
from webench.questions.overlap import OverlapReport
from webench.questions.register import Question, QuestionUse, read_register
from webench.questions.sources import read_questions
from webench.store import RunFolder, append_jsonl


@pytest.mark.parametrize("empty", ["", ",", " , "])
@pytest.mark.parametrize("flag", ["--questions", "--tests"])
def test_a_flag_that_names_nothing_is_refused_not_dropped(
    register: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], flag: str, empty: str
) -> None:
    asked = question_file(tmp_path / "asked.jsonl", [prompt("light", text=LIGHTHOUSE)])
    given = {"--questions": str(asked), "--tests": TABLE} | {flag: empty}
    argv = [word for item in given.items() for word in item]
    assert webench("check", "--register", register, *argv) == 2
    assert "names nothing" in capsys.readouterr().err


def test_a_check_says_which_closed_sets_it_compared_with(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    file, register = question_file(tmp_path / "q.jsonl", [prompt("q")]), tmp_path / "register.jsonl"
    argv: list[str | Path] = ["--register", register, "--questions", file]
    assert webench("record", *argv, "--use", "built", "--subject", TABLE) == 0
    assert webench("check", *argv) == 0
    assert "closed sets compared with: none" in capsys.readouterr().out
    assert webench("record", *argv, "--use", "closed", "--subject", "final set") == 0
    assert webench("check", *argv) == 1
    assert "closed sets compared with: final set" in capsys.readouterr().out


def test_the_register_holds_no_question_text(register: Path) -> None:
    held = register.read_text().lower()
    assert not [word for word in ("lighthouse", "varnholt", "kellmark", "example.org") if word in held]


@pytest.mark.parametrize("damage", ["", '{"use": "clo'])
def test_a_register_with_nothing_or_a_cut_line_passes_no_question(register: Path, tmp_path: Path, damage: str) -> None:
    register.write_text((register.read_text() if damage else "") + damage)
    asked = question_file(tmp_path / "asked.jsonl", [prompt("new")])
    assert webench("check", "--register", register, "--questions", asked) == 2
    assert webench("check", "--register", tmp_path / "none.jsonl", "--questions", asked) == 2


def test_a_cut_register_is_not_mended_by_dropping_its_last_use(register: Path, tmp_path: Path) -> None:
    register.write_bytes(cut := register.read_bytes()[:-40])
    asked = question_file(tmp_path / "asked.jsonl", [prompt("free")])
    assert webench("record", "--register", register, "--use", "read", "--subject", "x", "--questions", asked) == 2
    assert register.read_bytes() == cut


def test_a_question_file_given_as_the_register_is_left_alone_and_not_quoted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    file = question_file(tmp_path / "closed.jsonl", [prompt("budget", text=BUDGET)])
    before = file.read_bytes()
    assert webench("check", "--register", file, "--questions", file) == 2
    assert webench("record", "--register", file, "--use", "read", "--subject", "x", "--questions", file) == 2
    assert file.read_bytes() == before and "Kellmark" not in capsys.readouterr().err
    file.write_text(json.dumps({BUDGET: "library"}) + "\n")
    assert webench("check", "--register", file, "--questions", file) == 2
    assert "Kellmark" not in capsys.readouterr().err


def test_every_match_is_written_to_out(register: Path, tmp_path: Path) -> None:
    asked = question_file(tmp_path / "asked.jsonl", [prompt("new", text=LIGHTHOUSE_REWORDED), prompt("free")])
    out = tmp_path / "overlap.json"
    argv: list[str | Path] = ["--register", register, "--questions", asked, "--tests", TABLE, "--out", out]
    assert webench("check", *argv) == 1
    report = OverlapReport.model_validate_json(out.read_bytes())
    assert report.question_ids == ("new", "free") and report.worst() == {"new": "invalid"}
    limits = (report.close_likeness, report.similar_likeness, report.feed_questions)
    assert limits == (CLOSE, SIMILAR, FEED_QUESTIONS)


def test_out_never_replaces_what_the_check_reads(register: Path, tmp_path: Path) -> None:
    run = run_folder(tmp_path / "run", [prompt("free")], ["free"])
    (tmp_path / "ids.csv").write_text("id\nfree\n")
    argv: list[str | Path] = ["--register", register, "--questions", run, "--ids", tmp_path / "ids.csv"]
    for out in (register, RunFolder(run).responses, run / "new.json", tmp_path / "ids.csv"):
        before = out.read_bytes() if out.exists() else None
        assert webench("check", *argv, "--out", out) == 2
        assert (out.read_bytes() if out.exists() else None) == before


def test_out_in_another_letter_case_never_replaces_the_register(register: Path, tmp_path: Path) -> None:
    out = tmp_path / register.name.upper()
    if not out.exists():
        pytest.skip("this disk tells letter case apart")
    before = register.read_bytes()
    asked = question_file(tmp_path / "asked.jsonl", [prompt("new")])
    assert webench("check", "--register", register, "--questions", asked, "--out", out) == 2
    assert register.read_bytes() == before


def test_out_by_another_name_of_the_register_is_refused(register: Path, tmp_path: Path) -> None:
    (out := tmp_path / "linked.jsonl").hardlink_to(register)
    asked = question_file(tmp_path / "asked.jsonl", [prompt("new")])
    assert webench("check", "--register", register, "--questions", asked, "--out", out) == 2
    assert out.samefile(register)


@pytest.mark.parametrize("command", ["record", "check", "uses"])
def test_a_folder_given_as_the_register_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    asked = question_file(tmp_path / "asked.jsonl", [prompt("new")])
    given: list[str | Path] = [] if command == "uses" else ["--questions", asked]
    use = ["--use", "closed", "--subject", "final"] if command == "record" else []
    assert webench(command, "--register", tmp_path, *given, *use) == 2
    assert f"--register {tmp_path} is a folder" in capsys.readouterr().err


def test_a_folder_given_as_out_is_refused(register: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    asked = question_file(tmp_path / "asked.jsonl", [prompt("new")])
    (out := tmp_path / "reports").mkdir()
    assert webench("check", "--register", register, "--questions", asked, "--out", out) == 2
    assert f"--out {out} is a folder" in capsys.readouterr().err


def test_a_register_inside_the_repo_is_not_recorded_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (repo := tmp_path / "repo").mkdir()
    (elsewhere := tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(elsewhere)
    asked = question_file(tmp_path / "asked.jsonl", [prompt("new")])
    use = ["--questions", str(asked), "--use", "closed", "--subject", "final"]
    for given in ("register.jsonl", str(repo / "new" / "register.jsonl")):
        assert cli.run(["questions", "record", "--register", given, *use], root=repo) == 2
        assert "is inside this repo" in capsys.readouterr().err
    assert list(repo.iterdir()) == []


def test_a_report_inside_the_repo_is_not_written(
    register: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (repo := tmp_path / "repo").mkdir()
    (elsewhere := tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(elsewhere)
    asked = question_file(tmp_path / "asked.jsonl", [prompt("budget", text=BUDGET)])
    for given in ("overlap.json", str(repo / "new" / "overlap.json")):
        argv = ["questions", "check", "--register", str(register), "--questions", str(asked), "--out", given]
        assert cli.run(argv, root=repo) == 2
        assert f"--out {repo}" in (said := capsys.readouterr().err) and "is inside this repo" in said
    assert list(repo.iterdir()) == []


def test_out_never_replaces_a_suite_given_by_name_or_its_files(register: Path, tmp_path: Path) -> None:
    install_v2(data_sets := tmp_path / "data_sets")
    selection = QuestionSelection(refs=("v2-research",), data_sets=data_sets)
    for name in ("suites/v2-research.toml", "webrouter-v2/scale_r21.toml", "webrouter-v2/scale_r21.questions.jsonl"):
        before = (data_sets / name).read_bytes()
        with pytest.raises(ReportOverwritesInput):
            check_questions(register, selection, repo=ROOT, out=data_sets / name)
        assert (data_sets / name).read_bytes() == before


def test_the_report_names_the_register_it_compared_with(
    register: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A use recorded while the questions load isn't compared with, so its register's hash can't be the report's."""
    asked = question_file(tmp_path / "asked.jsonl", [prompt("new")])
    selection = QuestionSelection(refs=(str(asked),), data_sets=ROOT / "data_sets")
    compared = file_sha256(register)

    def read_while_another_use_is_recorded(*args: Any, **kwargs: Any) -> list[Question]:
        append_jsonl(register, QuestionUse(use="closed", subjects=("late",), on=date(2026, 1, 5), none_because="x"))
        return read_questions(*args, **kwargs)

    monkeypatch.setattr(questions_api, "read_questions", read_while_another_use_is_recorded)
    report = check_questions(register, selection, repo=ROOT)
    assert (report.closed_sets, report.register_sha256) == (("final",), compared)


@pytest.mark.parametrize("command", ["record", "check", "uses"])
def test_a_register_in_s3_is_refused_not_written_to_a_local_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    asked = question_file(tmp_path / "asked.jsonl", [prompt("new")])
    given = [] if command == "uses" else ["--questions", asked]
    use = ["--use", "closed", "--subject", "final"] if command == "record" else []
    argv = ["questions", command, "--register", "s3://bucket/register.jsonl", *map(str, given), *use]
    assert cli.run(argv, root=tmp_path) == 2
    assert "--register s3://bucket/register.jsonl" in capsys.readouterr().err
    assert [path.name for path in tmp_path.iterdir()] == ["asked.jsonl"]


@pytest.mark.parametrize("given", [["--split", ""], ["--split="], ["--on", ""], ["--ids", ""], ["--note", ""]])
def test_a_record_with_an_empty_flag_is_refused_not_widened(
    register: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], given: list[str]
) -> None:
    asked = question_file(tmp_path / "asked.jsonl", [prompt("a"), prompt("b", split="pick")])
    before = register.read_bytes()
    use = ["--use", "read", "--subject", "x"]
    assert webench("record", "--register", register, "--questions", asked, *use, *given) == 2
    assert f"after {given[0].rstrip('=')} names nothing" in capsys.readouterr().err
    assert register.read_bytes() == before


@pytest.mark.parametrize("tests", [["--tests", "search table, medium"], ["--tests=search table, medium"]])
def test_a_subject_with_a_comma_stays_one(register: Path, tmp_path: Path, tests: list[str]) -> None:
    table = question_file(tmp_path / "table.jsonl", [prompt("t", text="Who tends the Ostrel locks?")])
    other = question_file(tmp_path / "other.jsonl", [prompt("m", text="Which moss grows on Varnholt roofs?")])
    record = ["record", "--register", str(register), "--use", "built"]
    assert (
        webench(*record, "--subject", "search table, medium", 'the "d\u00e9ep" [100%], too', "--questions", table) == 0
    )
    assert webench(*record, "--subject", "medium", "--questions", other) == 0
    assert read_register(register).uses[-2].subjects == ("search table, medium", 'the "d\u00e9ep" [100%], too')
    assert webench("check", "--register", register, "--questions", other, *tests) == 0
    assert webench("check", "--register", register, "--questions", table, *tests) == 1
    assert webench("check", "--register", register, "--questions", table, "--tests", "medium", "--tests", TABLE) == 0
    assert webench("check", "--register", register, "--questions", other, "--tests", "medium", "--tests", TABLE) == 1


def test_other_commands_still_read_one_value_after_a_flag_that_is_a_list_here() -> None:
    settings = Webench(_cli_parse_args=cli.join_lists(["run", "--ids", "ids.csv", "research"]))
    assert settings.run is not None and settings.run.ids == Path("ids.csv")


def test_uses_lists_what_was_recorded(register: Path, capsys: pytest.CaptureFixture[str]) -> None:
    capsys.readouterr()
    assert webench("uses", "--register", register) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split("  ", 1)[1] for line in lines] == [f"built   {TABLE}: 2 questions", "closed  final: 1 questions"]


@pytest.mark.parametrize(
    "given", [[], ["--use", "tested", "--none-because", "x"], ["--questions", "a.jsonl", "--none-because", "x"]]
)
def test_a_use_needs_its_questions_or_why_there_are_none(tmp_path: Path, given: list[str]) -> None:
    argv: list[str | Path] = [
        "--register",
        tmp_path / "register.jsonl",
        "--subject",
        TABLE,
        *([] if "--use" in given else ["--use", "built"]),
    ]
    assert webench("record", *argv, *given) == 2
    assert not (tmp_path / "register.jsonl").exists()
