"""The router files a release run builds: the tool table always, the depth model and the provider table when asked."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.method_table_fakes import RESEARCH, SEARCH, board_file, metric
from tests.release_run_fakes import NEXT_DAY, PAIRS, attempt, snapshot, written
from tests.release_run_targets_fakes import (
    METHOD_TABLE,
    SHIPPED,
    STAGE2,
    TOOL_TABLE,
    FullBaseline,
    StoredOutside,
    boards_of,
    make_full_root,
)
from webench.errors import WebenchError
from webench.hashing import file_sha256


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_full_root(tmp_path)


@pytest.mark.parametrize(
    ("depth", "boards", "built", "routers"),
    [
        (False, False, {TOOL_TABLE}, {"table"}),
        (True, False, {TOOL_TABLE, STAGE2}, {"table", "two_stage"}),
        (False, True, {TOOL_TABLE, METHOD_TABLE}, {"table"}),
        (True, True, {TOOL_TABLE, STAGE2, METHOD_TABLE}, {"table", "two_stage"}),
    ],
    ids=["neither", "depth", "boards", "both"],
)
def test_only_the_files_asked_for_are_built_scored_and_piloted(
    root: Path, depth: bool, boards: bool, built: set[str], routers: set[str]
) -> None:
    baseline = FullBaseline()
    baseline.served[TOOL_TABLE] = baseline.served[TOOL_TABLE].replace(b"[1, 1, 2, 1, 5]", b"[1, 1, 3, 1, 5]", 1)
    outside = StoredOutside(baseline=baseline)
    outcome = attempt(root, outside, depth=depth, boards=boards_of(root) if boards else ())
    candidate = root / "out" / "candidate"

    assert outcome.result.result == "passed" and len(outside.asked()) == PAIRS
    assert {path.name for path in candidate.glob("*.json")} == built | {"candidate.json", "router_eval.json"}
    record = written(root, "candidate/candidate.json")
    assert record["files"] == {name: file_sha256(candidate / name) for name in built}
    assert {score["router"] for score in written(root, "candidate/router_eval.json")["results"]} == routers
    tree = outside.wheels.last_tree()
    assert {name: tree[name] for name in built} == {name: (candidate / name).read_bytes() for name in built}
    assert sorted(outcome.result.replaced) == sorted(built)
    assert sorted(outcome.result.kept) == sorted(set(SHIPPED) - built)


@pytest.mark.parametrize("target", [STAGE2, METHOD_TABLE])
def test_a_tool_table_the_baseline_already_ships_still_pilots_when_another_file_differs(
    root: Path, target: str
) -> None:
    over: dict[str, Any] = {"depth": True} if target == STAGE2 else {"boards": boards_of(root)}
    outside = StoredOutside(baseline=FullBaseline())
    outcome = attempt(root, outside, **over)
    assert outcome.result.result == "passed" and len(outside.asked()) == PAIRS
    assert target in outcome.result.replaced


def test_the_depth_model_carries_the_runs_training_date(root: Path) -> None:
    attempt(root, StoredOutside(baseline=FullBaseline()), depth=True)
    artifacts = written(root, "candidate/candidate.json")["artifacts"]
    assert artifacts["stage2"]["trained_at"] == artifacts["tool_table"]["trained_at"] == "2027-03-01"


def test_the_provider_tables_carried_rows_come_from_the_baseline_compared_against(root: Path) -> None:
    attempt(root, StoredOutside(baseline=FullBaseline(latest="0.19.0")), boards=boards_of(root), baseline="0.17.0")
    arms = [row["arm"] for row in written(root, "candidate/method_table.json")["rows"]]
    assert arms == [RESEARCH, SEARCH, "example.extract@0.17.0"]


def test_a_board_in_the_object_store_is_built_from(root: Path) -> None:
    search, research = boards_of(root)
    outside = StoredOutside(baseline=FullBaseline())
    outside.store.put("bucket", "boards/search.json", Path(search).read_bytes())
    attempt(root, outside, boards=("s3://bucket/boards/search.json", research))
    arms = [row["arm"] for row in written(root, "candidate/method_table.json")["rows"]]
    assert arms == [RESEARCH, SEARCH, "example.extract@0.18.0"]


def test_a_resume_after_the_cap_rebuilds_none_of_the_files(root: Path) -> None:
    over: dict[str, Any] = {"depth": True, "boards": boards_of(root)}
    first = StoredOutside(baseline=FullBaseline())
    stopped = attempt(root, first, max_usd=0.10, **over)
    assert stopped.result.result == "incomplete" and 0 < len(first.asked()) < PAIRS
    kept = snapshot(root / "out" / "candidate")
    assert {TOOL_TABLE, STAGE2, METHOD_TABLE, "candidate.json", "router_eval.json"} <= set(kept)

    second = StoredOutside(day=NEXT_DAY, baseline=FullBaseline(latest="0.19.0"))
    outcome = attempt(root, second, **over)
    assert snapshot(root / "out" / "candidate") == kept
    assert outcome.result.result == "passed"
    assert (outcome.result.baseline, outcome.result.candidate_release) == ("0.18.0", stopped.result.candidate_release)
    assert len(second.asked()) == PAIRS - len(first.asked()) and not set(second.asked()) & set(first.asked())


def change_board(root: Path) -> None:
    board_file(root / "boards" / "search.json", "search", [metric(SEARCH, cost_per_query_usd=0.02)])


def change_vendor_configs(root: Path) -> None:
    with (root / "vendor_configs.toml").open("a") as configs:
        configs.write("\n# a new comment\n")


@pytest.mark.parametrize(
    ("change", "names"),
    [(change_board, "board"), (change_vendor_configs, "vendor_configs")],
    ids=["board", "vendor-configs"],
)
def test_a_provider_table_input_that_changed_since_the_first_attempt_is_refused(
    root: Path, change: Callable[[Path], None], names: str
) -> None:
    baseline = FullBaseline()
    baseline.served[TOOL_TABLE] = baseline.served[TOOL_TABLE].replace(b"[1, 1, 2, 1, 5]", b"[1, 1, 3, 1, 5]", 1)
    first = attempt(root, StoredOutside(baseline=baseline), boards=boards_of(root), max_usd=0.10)
    assert first.result.result == "incomplete"
    change(root)
    before, outside = snapshot(root / "out"), StoredOutside(day=NEXT_DAY, baseline=FullBaseline())
    with pytest.raises(WebenchError) as refused:
        attempt(root, outside, boards=boards_of(root))
    assert names in str(refused.value).replace(str(root), "")
    assert snapshot(root / "out") == before
    assert (outside.started, outside.wheels.built) == (0, [])
