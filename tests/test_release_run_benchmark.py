"""`webench release run --benchmark <folder>`: the provider table is built from a finished benchmark's boards, whose
cost and result the run keeps and its report points to; an unfinished one is refused, with no fallback."""

import shutil
from pathlib import Path

import pytest

from tests.release_run_fakes import attempt, written
from tests.release_run_targets_fakes import TOOL_TABLE, FullBaseline, StoredOutside, boards_of, make_full_root
from webench.api.release_benchmark import BenchmarkCost, BenchmarkResult, ConfigSpend, Spend, ToolSpend
from webench.errors import BenchmarkUnfinished, WebenchError
from webench.hashing import file_sha256


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_full_root(tmp_path)


def _benchmark(root: Path, result: str = "complete", limit: int = 0) -> Path:
    folder = root / "bench"
    search, research = boards_of(root)
    for tool, board in (("search", search), ("research", research)):
        (folder / f"{tool}-run").mkdir(parents=True)
        shutil.copy(board, folder / f"{tool}-run" / "board.json")
    spend = ToolSpend(
        run="search-run",
        vendor_configs=(ConfigSpend(vendor_config="exa.search@low", estimate_usd=2, actual_usd=1.5),),
        answer_writer=Spend(estimate_usd=0.5, actual_usd=0.25),
        judge=Spend(estimate_usd=3, actual_usd=0, unknown_cost_calls=10),
    )
    cost = BenchmarkCost(
        tools={"search": spend, "research": spend.model_copy(update={"run": "research-run"})},
        estimate_usd=11,
        actual_usd=3.5,
    )
    outcome = BenchmarkResult(
        result=result,
        stopped=None if result == "complete" else "spent $50.00 of the $50.00 cap",
        boards={"search": "search-run/board.json", "research": "research-run/board.json"},
        results="s3://bucket/benchmarks/one",
        limit=limit,
    )
    (folder / "cost.json").write_text(cost.model_dump_json())
    (folder / "benchmark_result.json").write_text(outcome.model_dump_json())
    return folder


def _changed_baseline() -> StoredOutside:
    baseline = FullBaseline()
    baseline.served[TOOL_TABLE] = baseline.served[TOOL_TABLE].replace(b"[1, 1, 2, 1, 5]", b"[1, 1, 3, 1, 5]", 1)
    return StoredOutside(baseline=baseline)


def test_a_finished_benchmarks_boards_build_the_provider_table_and_the_report_points_to_its_cost(root: Path) -> None:
    folder = _benchmark(root)
    outcome = attempt(root, _changed_baseline(), benchmark=folder)

    assert outcome.result.result == "passed"
    assert "method_table.json" in written(root, "candidate/candidate.json")["files"]
    report = written(root, "run_report.json")
    assert report["schema_version"] == 2
    assert report["boards"] == [file_sha256(Path(board)) for board in boards_of(root)]
    assert report["benchmark"] == {
        "result": "benchmark/benchmark_result.json",
        "cost": "benchmark/cost.json",
        "location": "s3://bucket/benchmarks/one",
    }
    for name in (report["benchmark"]["result"], report["benchmark"]["cost"]):
        assert (root / "out" / name).read_bytes() == (folder / Path(name).name).read_bytes()
    costs = {cost["step"]: cost for cost in report["cost"]}
    assert (costs["benchmark"]["estimate_usd"], costs["benchmark"]["actual_usd"]) == (5, 3.5)
    assert (costs["benchmark_judge"]["estimate_usd"], costs["benchmark_judge"]["actual_usd"]) == (6, 0)


def test_a_run_without_a_benchmark_reports_none(root: Path) -> None:
    attempt(root, _changed_baseline())
    report = written(root, "run_report.json")
    assert report["benchmark"] is None
    assert {cost["step"] for cost in report["cost"]} == {"build", "router_eval", "pilot"}


@pytest.mark.parametrize("damage", ["incomplete", "no result", "no board", "a sample"])
def test_an_unfinished_benchmark_is_refused_before_the_run_starts(root: Path, damage: str) -> None:
    folder = _benchmark(root, "incomplete" if damage == "incomplete" else "complete", 3 if damage == "a sample" else 0)
    if damage == "no result":
        (folder / "benchmark_result.json").unlink()
    if damage == "no board":
        (folder / "research-run" / "board.json").unlink()
    with pytest.raises(BenchmarkUnfinished, match=str(folder)):
        attempt(root, _changed_baseline(), benchmark=folder)
    assert not (root / "out").exists()


def test_boards_and_a_benchmark_together_are_refused(root: Path) -> None:
    with pytest.raises(WebenchError, match="--boards or --benchmark"):
        attempt(root, _changed_baseline(), benchmark=_benchmark(root), boards=boards_of(root))
    assert not (root / "out").exists()
