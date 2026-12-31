"""``webench release run`` where half or full ran on another candidate than the one on disk, beside a result about
either: refused, with nothing asked and the result as it was."""

import shutil
from pathlib import Path

import pytest

from tests.release_run_fakes import Outside, attempt, make_root
from tests.release_run_targets_fakes import RESULTS, StoredOutside
from tests.storage_fakes import MemoryStore
from tests.test_release_report import stage
from tests.test_release_run_own_candidate import (
    BUILDER,
    assert_refused_leaving_everything,
    baseline_of,
    changed_builder,
    other_candidate,
    put_on_disk,
    recorded,
)
from webench.api.router_build import build_tool_table


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


@pytest.mark.parametrize(
    ("verdict", "ran_on", "on_disk"),
    [
        ("unchanged", {"half": "new"}, "first"),
        ("unchanged", {"half": "first"}, "new"),
        ("unchanged", {"half": "new", "full": "first"}, "new"),
        ("passed", {"half": "new", "full": "first"}, "new"),
    ],
    ids=[
        "unchanged, half of another",
        "unchanged, half of it and another on disk",
        "unchanged, half of the one on disk and full of the one before",
        "passed, half of the one on disk and full of the one before",
    ],
)
def test_a_release_run_beside_a_later_stage_of_another_candidate_is_refused_and_keeps_the_result(
    root: Path, monkeypatch: pytest.MonkeyPatch, verdict: str, ran_on: dict[str, str], on_disk: str
) -> None:
    """The result is about the first candidate."""
    store, baseline = MemoryStore(), baseline_of(verdict)
    recorded(root, verdict, store)
    first = shutil.copytree(root / "out" / "candidate", root / "first")
    folders = {"first": first, "new": other_candidate(root, monkeypatch)}
    for name, candidate in ran_on.items():
        stage(root, name, Outside(baseline=baseline), candidate=str(folders[candidate]))
    put_on_disk(root, folders[on_disk])
    monkeypatch.setattr(BUILDER, changed_builder if on_disk == "new" else build_tool_table)

    def run_again(root: Path, outside: StoredOutside) -> None:
        outside.baseline = baseline
        attempt(root, outside, results=RESULTS)

    assert_refused_leaving_everything(root, store, run_again)
