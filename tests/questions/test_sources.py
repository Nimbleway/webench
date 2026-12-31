"""Where ``webench questions`` reads its questions from, and what it refuses to read."""

import json
from datetime import date
from pathlib import Path

import pytest

from tests.fixtures import prompt
from tests.questions.helpers import BUDGET, LIGHTHOUSE, ROOT, question_file, run_folder, webench
from tests.v2_root import V2_ROOT, v2_rows
from webench.api import questions as questions_api
from webench.api.questions import QuestionSelection, check_questions, record_questions
from webench.hashing import sha256_hex
from webench.questions.register import read_register
from webench.store import RunFolder


def test_a_run_with_closed_questions_in_a_harmlessly_named_folder_is_refused(
    register: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    asked = [prompt("easy-1", text="What is a tram?"), prompt("easy-2", text=BUDGET.upper())]
    run = run_folder(tmp_path / "runs" / "everyday-development", asked, ["easy-1", "easy-2"])
    assert webench("check", "--register", register, "--questions", run) == 1
    out = capsys.readouterr().out
    assert "invalid   closed final" in out and "1 by same wording: easy-2" in out
    assert "REFUSED" in out


def test_a_run_is_held_to_the_questions_it_asked_whatever_its_folder_is_called(register: Path, tmp_path: Path) -> None:
    suite = [prompt("free", text="What is a tram?"), prompt("budget", text=BUDGET)]
    run = run_folder(tmp_path / "closed-final-held-out", suite, ["free"])
    assert webench("check", "--register", register, "--questions", run) == 0


def test_a_suite_given_as_two_runs_counts_each_question_once(register: Path, tmp_path: Path) -> None:
    runs = [run_folder(tmp_path / name, [prompt("a"), prompt("b")], ["a", "b"]) for name in ("one", "two")]
    selection = QuestionSelection(refs=tuple(map(str, runs)), data_sets=ROOT / "data_sets")
    assert len(record_questions(register, selection, use="read", subjects=["x"], repo=ROOT).questions) == 2
    report = check_questions(register, selection, repo=ROOT)
    assert (report.question_ids, report.page_unknown) == (("a", "b"), 2)


def test_a_check_of_no_question_does_not_pass(register: Path, tmp_path: Path) -> None:
    never_asked = run_folder(tmp_path / "planned", [prompt("budget", text=BUDGET)], [])
    assert webench("check", "--register", register, "--questions", never_asked) == 2


def test_a_run_whose_answers_have_no_question_is_refused(register: Path, tmp_path: Path) -> None:
    run = run_folder(tmp_path / "mixed", [prompt("free")], ["free", "budget"])
    assert webench("check", "--register", register, "--questions", run) == 2


def test_no_source_is_dropped_because_another_has_questions(register: Path, tmp_path: Path) -> None:
    asked = run_folder(tmp_path / "asked", [prompt("free")], ["free"])
    planned = run_folder(tmp_path / "planned", [prompt("budget", text=BUDGET)], [])
    assert webench("check", "--register", register, "--questions", asked, planned) == 2


def test_a_run_whose_last_response_was_cut_is_refused(register: Path, tmp_path: Path) -> None:
    run = run_folder(tmp_path / "cut", [prompt("free"), prompt("budget", text=BUDGET)], ["free", "budget"])
    responses = RunFolder(run).responses
    responses.write_bytes(responses.read_bytes()[:-20])
    assert webench("check", "--register", register, "--questions", run) == 2


def test_every_ids_file_counts_and_a_split_may_drop_none_of_them(register: Path, tmp_path: Path) -> None:
    asked = question_file(tmp_path / "asked.jsonl", [prompt("a"), prompt("b", split="pick"), prompt("c")])
    (tmp_path / "one.csv").write_text("id\na\n")
    (tmp_path / "two.csv").write_text("id\nb\n")
    named: list[str | Path] = ["--ids", tmp_path / "one.csv", "--ids", tmp_path / "two.csv"]
    argv: list[str | Path] = ["--register", register, "--questions", asked, *named]
    assert webench("record", *argv, "--use", "read", "--subject", "x") == 0
    assert [question.id for question in read_register(register).uses[-1].questions] == ["a", "b"]
    assert webench("check", *argv, "--split", "pick") == 2


def test_an_ids_file_that_names_none_does_not_pass(register: Path, tmp_path: Path) -> None:
    asked = question_file(tmp_path / "asked.jsonl", [prompt("budget", text=BUDGET)])
    (tmp_path / "ids.csv").write_text("id\n")
    assert webench("check", "--register", register, "--questions", asked, "--ids", tmp_path / "ids.csv") == 2


def test_an_id_no_list_holds_is_refused(register: Path, tmp_path: Path) -> None:
    asked = question_file(tmp_path / "asked.jsonl", [prompt("new")])
    (tmp_path / "ids.csv").write_text("id\nnew\ntypo\n")
    assert webench("check", "--register", register, "--questions", asked, "--ids", tmp_path / "ids.csv") == 2


def test_a_bad_row_is_named_without_its_text(
    register: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "asked.jsonl").write_text(json.dumps({"query": LIGHTHOUSE}) + "\n")
    assert webench("check", "--register", register, "--questions", tmp_path / "asked.jsonl") == 2
    said = capsys.readouterr().err
    assert "asked.jsonl, line 1: not a question (id: Field required)" in said and "lighthouse" not in said


def test_a_dataset_row_or_a_response_that_cannot_be_read_is_not_quoted(
    register: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = run_folder(tmp_path / "run", [prompt("budget", text=BUDGET)], [])
    RunFolder(run).responses.write_text(json.dumps({"id": "budget", "text": BUDGET}) + "\n")
    row = json.dumps({"id": "budget", "query": BUDGET, "split": "test"}).encode() + b"\n"
    dataset = dataset_of(tmp_path / "dataset", row)
    for source, reason in ((run, "prompt_id: Field required"), (dataset, "tool: Field required")):
        assert webench("check", "--register", register, "--questions", source) == 2
        said = capsys.readouterr().err
        assert reason in said and "Kellmark" not in said


def test_a_file_that_is_not_utf_8_is_named_as_such(
    register: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "asked.jsonl").write_bytes(b'{"id": "q1", "query": "Which h\xf4tel?"}\n')
    assert webench("check", "--register", register, "--questions", tmp_path / "asked.jsonl") == 2
    assert "not UTF-8" in capsys.readouterr().err


def dataset_of(folder: Path, rows: bytes) -> Path:
    folder.mkdir()
    (folder / "q.jsonl").write_bytes(rows)
    file = f'name = "q.jsonl"\nsha256 = "{sha256_hex(rows)}"\nsource = "x"\nlicense = "x"\ntools = ["research"]\n'
    (folder / "manifest.toml").write_text(f"[[files]]\n{file}")
    return folder


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"id": ""}, "id: "),
        ({"query": "?!"}, "query: "),
        ({"query": "___"}, "query: "),
        ({"query": "(Asked as of 2026-11-20.)"}, "query: "),
    ],
)
@pytest.mark.parametrize("held_by", ["file", "dataset"])
def test_a_question_without_an_id_or_a_word_is_refused_not_called_invalid(
    register: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    fields: dict[str, str],
    reason: str,
    held_by: str,
) -> None:
    row = {"id": "q1", "query": "Why?", "tool": "research", "split": "test"} | fields
    data = json.dumps(row).encode() + b"\n"
    source = tmp_path / "asked.jsonl"
    source.write_bytes(data)
    if held_by == "dataset":
        source = dataset_of(tmp_path / "dataset", data)
    assert webench("check", "--register", register, "--questions", source) == 2
    said = capsys.readouterr().err
    assert f"question 1: not a question ({reason}" in said or f"line 1: not a question ({reason}" in said


def test_an_ids_file_or_a_dataset_that_is_not_utf_8_is_named_as_such(
    register: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    asked = question_file(tmp_path / "asked.jsonl", [prompt("new")])
    (ids := tmp_path / "ids.csv").write_bytes(b"id,note\nnew,h\xf4tel\n")
    assert webench("check", "--register", register, "--questions", asked, "--ids", ids) == 2
    said = capsys.readouterr().err
    assert "ids.csv" in said and "not UTF-8" in said
    row = b'{"id": "q1", "query": "Which h\xf4tel?", "tool": "research", "split": "test"}\n'
    assert webench("check", "--register", register, "--questions", dataset_of(tmp_path / "dataset", row)) == 2
    said = capsys.readouterr().err
    assert "q.jsonl" in said and "not UTF-8" in said


def test_an_error_nobody_foresaw_does_not_say_a_question_is_invalid(
    register: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreadable(*args: object, **given: object) -> None:
        raise PermissionError("no access")

    monkeypatch.setattr(questions_api, "read_questions", unreadable)
    asked = question_file(tmp_path / "asked.jsonl", [prompt("new")])
    assert webench("check", "--register", register, "--questions", asked) == 2


def test_only_the_named_split_of_a_suite_is_recorded(tmp_path: Path) -> None:
    register = tmp_path / "register.jsonl"
    picked = QuestionSelection(refs=("v2-research",), data_sets=V2_ROOT / "data_sets", split="pick")
    record_questions(register, picked, use="read", subjects=["a first look"], repo=ROOT, on=date(2026, 1, 5))
    (use,) = read_register(register).uses
    rows = [*v2_rows("scale_r21"), *v2_rows("scale_r22")]
    assert [question.id for question in use.questions] == [row["id"] for row in rows if row["split"] == "pick"]
    assert use.on == date(2026, 1, 5)
