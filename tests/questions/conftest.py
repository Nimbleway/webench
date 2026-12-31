from pathlib import Path

import pytest

from tests.fixtures import prompt
from tests.questions.helpers import BRIDGES, BUDGET, LIGHTHOUSE, REPORT_PAGE, TABLE, question_file, webench
from webench.cli import env


@pytest.fixture(autouse=True)
def _no_key_files(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(env, "run_env", lambda root: {})


@pytest.fixture
def register(tmp_path: Path) -> Path:
    """The lighthouse and bridge questions built the table; the budget question is closed."""
    path = tmp_path / "register.jsonl"
    built = question_file(
        tmp_path / "built.jsonl",
        [prompt("light", text=LIGHTHOUSE, source_url=REPORT_PAGE), prompt("bridge", text=BRIDGES)],
    )
    closed = question_file(tmp_path / "closed.jsonl", [prompt("budget", text=BUDGET)])
    assert webench("record", "--register", path, "--use", "built", "--subject", TABLE, "--questions", built) == 0
    assert webench("record", "--register", path, "--use", "closed", "--subject", "final", "--questions", closed) == 0
    return path
