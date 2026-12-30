"""No question that built a candidate file may test it: by its id, or by the same wording under another id."""

import json
from pathlib import Path

import pytest

from tests.validation_fakes import built_from
from webench.built_from import BUILT_FROM_FILE, refuse_overlap
from webench.errors import InvalidBuiltFrom, QuestionListMissing, SuiteBuiltTheCandidate
from webench.models import Prompt

TABLE = "method_table.json"
SHA = "ab" * 32


def question(id: str, query: str, **fields: object) -> Prompt:
    return Prompt.model_validate({"id": id, "tool": "search", "query": query, "split": "test", **fields})


ASKED = [
    question("q1", "Who won the 2026 World Cup?", source_url="https://www.example.com/Cup/?ref=x"),
    question("q2", "Price of tin today"),
]


def check(path: Path, changed: tuple[str, ...] = (TABLE,)) -> list[str]:
    return refuse_overlap(path, dict.fromkeys(changed, SHA), ASKED)


@pytest.mark.parametrize(
    "behind",
    [
        {"id": "q1", "query": "another wording"},
        {"id": "other", "query": "who won the 2026  world cup"},
        {"id": "other", "query": "the final score", "url": "http://example.com/cup"},
    ],
    ids=["same-id", "same-wording", "same-page"],
)
def test_a_question_that_built_a_changed_file_is_refused_and_named_without_its_text(
    tmp_path: Path, behind: dict[str, str]
) -> None:
    path = built_from(tmp_path / BUILT_FROM_FILE, [TABLE], [behind, {"id": "free", "query": "nothing alike"}])
    with pytest.raises(SuiteBuiltTheCandidate, match=rf"1 of the 2 questions built {TABLE} or .*\(q1\)") as refused:
        check(path)
    assert "World Cup" not in str(refused.value)


def test_other_questions_test_the_file_and_what_wasnt_checked_is_said(tmp_path: Path) -> None:
    built = built_from(tmp_path / BUILT_FROM_FILE, [TABLE], [{"id": "q3", "query": "nothing alike"}])
    assert check(built) == [
        "overlap: close wording not checked, only the same words",
        "overlap: page not checked for 1 of the 2 questions asked: none is named",
        "overlap: page not checked for 1 questions that built the candidate: none is listed",
    ]


def test_nothing_is_left_unchecked_when_no_question_built_the_file(tmp_path: Path) -> None:
    assert check(built_from(tmp_path / BUILT_FROM_FILE, [TABLE])) == []


def test_a_file_the_candidate_didnt_change_needs_no_list(tmp_path: Path) -> None:
    assert check(tmp_path / "missing.json", changed=()) == []


def test_a_changed_file_nothing_is_said_about_is_refused(tmp_path: Path) -> None:
    with pytest.raises(QuestionListMissing, match="list the questions"):
        check(tmp_path / "missing.json")
    path = built_from(tmp_path / BUILT_FROM_FILE, [TABLE])
    with pytest.raises(QuestionListMissing, match=r"tool_table\.json"):
        check(path, changed=(TABLE, "tool_table.json"))


@pytest.mark.parametrize(
    ("entry", "error"),
    [
        ({}, QuestionListMissing),
        ({"none_because": "written by hand", "sha256": "cd" * 32}, QuestionListMissing),
        ({"questions": [{"id": "q3", "wording_sha256": "the text itself", "page_sha256": []}]}, InvalidBuiltFrom),
        ({"questions": [{"id": "q3", "wording_sha256": SHA}]}, InvalidBuiltFrom),
    ],
    ids=["says-nothing", "lists-another-files", "holds-text", "says-nothing-of-pages"],
)
def test_a_list_that_doesnt_settle_it_is_refused(tmp_path: Path, entry: object, error: type[Exception]) -> None:
    path = tmp_path / BUILT_FROM_FILE
    path.write_text(json.dumps({"schema_version": 1, "files": {TABLE: entry}}))
    with pytest.raises(error):
        check(path)
