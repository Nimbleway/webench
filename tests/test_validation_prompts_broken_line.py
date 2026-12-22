"""``--out`` refuses a ``prompts.jsonl`` that holds the suite's questions and then a line no run wrote."""

from pathlib import Path

import pytest

from tests.test_validation_commands import plan_of, request, runtime_of
from tests.test_validation_release import make_root
from tests.validation_fakes import Workers
from webench.errors import NotARunFolder
from webench.validation.commands import validate


@pytest.mark.parametrize("added", ["my own note", '{"id": "mi'])
def test_the_suites_questions_followed_by_a_broken_line_are_refused_and_left_unchanged(
    tmp_path: Path, added: str
) -> None:
    root, first, out = make_root(tmp_path), tmp_path / "first", tmp_path / "mine"
    validate(root, request(root, out=first), {}, runtime_of(Workers()))
    mine = (first / "prompts.jsonl").read_text() + added
    (out / "locks").mkdir(parents=True)
    (out / "prompts.jsonl").write_text(mine)
    with pytest.raises(NotARunFolder):
        plan_of(root, request(root, out=out))
    assert (out / "prompts.jsonl").read_text() == mine
