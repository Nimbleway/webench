"""A refused ``webench release report`` looks up today's released tables to say what to do next. When they can't be
looked up, it is refused as it would have been."""

from pathlib import Path

import pytest

from tests.release_run_fakes import ServedBaseline, make_root, snapshot
from tests.release_run_targets_fakes import StoredOutside
from tests.storage_fakes import MemoryStore
from tests.test_release_refusal_next_step import RUN_AGAIN, assert_says, recorded, report_command, tables
from tests.test_release_run_own_candidate import table_of, uploads
from tests.test_release_run_tables_release import FIRST
from webench.errors import BaselineUnavailable
from webench.validation.candidate_build import Baseline


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return make_root(tmp_path)


class CantBeLookedUp(ServedBaseline):
    """A baseline whose version can't be had: ``error`` stops the lookup."""

    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    def fetch(self, version: str, cache: Path) -> Baseline:
        self.fetched.append(version)
        raise self.error


@pytest.mark.parametrize(
    "error",
    [
        BaselineUnavailable("webrouter 0.18.0: PyPI can't be reached"),
        ValueError("not a version"),
        TimeoutError("timed out"),
    ],
    ids=["offline", "ValueError", "TimeoutError"],
)
def test_a_report_refused_while_the_tables_cant_be_looked_up_says_the_same_and_changes_no_file(
    root: Path, capsys: pytest.CaptureFixture[str], error: Exception
) -> None:
    store = MemoryStore()
    recorded(root, store, "half")
    table_of(root).unlink()
    before, uploaded = snapshot(root / "out"), uploads(store)
    capsys.readouterr()

    said = []
    unreachable = CantBeLookedUp(error)
    for baseline in (tables(FIRST), unreachable):
        assert report_command(root, StoredOutside(store=store, baseline=baseline)) == 2
        said.append(capsys.readouterr().err)
        assert snapshot(root / "out") == before and uploads(store) == uploaded
    assert unreachable.fetched == ["0.18.0"]
    assert said[1] == said[0] and "tool_table.json" in said[0]
    assert_says(said[0], RUN_AGAIN)
