"""What a release run, or its plan, refuses before anything is built or recorded."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.release_run_fakes import attempt
from tests.release_run_targets_fakes import (
    METHOD_TABLE,
    STAGE2,
    FullBaseline,
    StoredOutside,
    boards_of,
    make_full_root,
    planned,
    release_without,
)
from webench.errors import WebenchError


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_full_root(tmp_path)


def assert_refused(root: Path, act: Callable[..., Any], outside: StoredOutside, names: str, **over: Any) -> None:
    """The command is refused naming the thing at fault, with nothing built, recorded, made or uploaded."""
    with pytest.raises(WebenchError) as refused:
        act(root, outside, **over)
    assert names in str(refused.value).replace(str(root), "").replace("-", "_")
    out = root / "out"
    assert not out.exists() or not any(out.iterdir())
    assert (outside.started, outside.scorers, outside.wheels.built, outside.store.written) == (0, 0, [], [])


both_commands = pytest.mark.parametrize("act", [attempt, planned], ids=["run", "plan"])


@both_commands
@pytest.mark.parametrize("target", [METHOD_TABLE, STAGE2])
def test_a_file_the_baseline_doesnt_read_is_refused(root: Path, act: Callable[..., Any], target: str) -> None:
    ships = tuple(name for name in FullBaseline().names if name != target)
    over: dict[str, Any] = {"depth": True} if target == STAGE2 else {"boards": boards_of(root)}
    assert_refused(root, act, StoredOutside(baseline=FullBaseline(ships=ships)), target, **over)


@both_commands
@pytest.mark.parametrize(
    ("section", "depth", "boards"),
    [
        ("tool_table", False, False),
        ("router_eval", False, False),
        ("stage2", True, False),
        ("method_table", False, True),
    ],
)
def test_a_release_file_without_a_section_a_step_needs_is_refused(
    root: Path, act: Callable[..., Any], section: str, depth: bool, boards: bool
) -> None:
    (root / "release.toml").write_text(release_without(section))
    over: dict[str, Any] = {"depth": depth, "boards": boards_of(root) if boards else ()}
    assert_refused(root, act, StoredOutside(baseline=FullBaseline()), section, **over)


@pytest.mark.parametrize("target", [METHOD_TABLE, STAGE2])
def test_a_section_and_a_baseline_file_are_needed_only_by_the_step_that_uses_them(root: Path, target: str) -> None:
    unused = STAGE2 if target == METHOD_TABLE else METHOD_TABLE
    (root / "release.toml").write_text(release_without(unused.removesuffix(".json")))
    ships = tuple(name for name in FullBaseline().names if name != unused)
    over: dict[str, Any] = {"depth": True} if target == STAGE2 else {"boards": boards_of(root)}
    outcome = attempt(root, StoredOutside(baseline=FullBaseline(ships=ships)), **over)
    assert outcome.result.result == "passed" and target in outcome.result.replaced


@both_commands
def test_no_spend_cap_anywhere_is_refused(root: Path, act: Callable[..., Any]) -> None:
    (root / "release.toml").write_text(release_without("caps"))
    assert_refused(root, act, StoredOutside(baseline=FullBaseline()), "max_usd")


def test_a_spend_cap_given_needs_none_in_the_release_file(root: Path) -> None:
    (root / "release.toml").write_text(release_without("caps"))
    baseline = FullBaseline()
    baseline.served.clear()
    assert attempt(root, StoredOutside(baseline=baseline), max_usd=9.0).result.result == "passed"


@both_commands
@pytest.mark.parametrize(
    ("over", "names"),
    [({"suite": "no_such_suite"}, "no_such_suite"), ({"models": ["no_such_model"]}, "no_such_model")],
    ids=["suite", "model"],
)
def test_an_unknown_suite_or_model_is_refused(
    root: Path, act: Callable[..., Any], over: dict[str, Any], names: str
) -> None:
    assert_refused(root, act, StoredOutside(baseline=FullBaseline()), names, **over)


@both_commands
@pytest.mark.parametrize("results", ["out", "out/results", "release.toml/results"])
def test_results_inside_the_folder_or_under_a_file_is_refused(
    root: Path, act: Callable[..., Any], results: str
) -> None:
    outside = StoredOutside(baseline=FullBaseline())
    assert_refused(root, act, outside, results, results=str(root / results))
    assert (root / "release.toml").read_text() == release_without()
