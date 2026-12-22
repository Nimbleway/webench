"""A paid stage with nothing judged on both sides never passes, and ``--out`` takes a ``prompts.jsonl`` with no
``validation.json`` as an interrupted run's only when it holds the suite's questions."""

import shutil
from pathlib import Path

import pytest

from tests.test_validation_commands import plan_of, request, runtime_of
from tests.test_validation_release import make_root
from tests.test_validation_report import BASE, CANDIDATE, answers, report
from tests.validation_fakes import Workers
from webench.errors import WebenchError
from webench.validation.commands import validate
from webench.validation.gate import gate
from webench.validation.thresholds import Thresholds


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


@pytest.mark.parametrize("stage", ["half", "full"])
def test_a_stage_with_nothing_judged_on_both_sides_fails_even_with_no_judged_minimum(
    tmp_path: Path, stage: str
) -> None:
    made = report(tmp_path, answers(BASE), answers(CANDIDATE), stage=stage)
    unjudged = made.model_copy(update={"pooled": None})
    result = gate(unjudged, Thresholds(min_judged=0))
    assert not result.passed
    assert [f for f in result.failures if "no question was judged on both sides" in f]


@pytest.mark.parametrize("mine", ['{"id": "mine", "text": "my own question"}\n', "not json\n"])
def test_a_users_prompts_beside_a_locks_folder_are_refused_and_left_unchanged(root: Path, mine: str) -> None:
    out = root / "mine"
    (out / "locks").mkdir(parents=True)
    (out / "prompts.jsonl").write_text(mine)
    with pytest.raises(WebenchError):
        plan_of(root, request(root, out=out))
    assert (out / "prompts.jsonl").read_text() == mine


def test_an_interrupted_first_run_with_the_suites_questions_resumes(root: Path) -> None:
    out = root / "interrupted"
    validate(root, request(root, out=out), {}, runtime_of(Workers()))
    for entry in out.iterdir():
        if entry.is_dir() and entry.name != "locks":
            shutil.rmtree(entry)
        elif entry.is_file() and entry.name != "prompts.jsonl":
            entry.unlink()
    assert validate(root, request(root, out=out), {}, runtime_of(Workers())).answered
