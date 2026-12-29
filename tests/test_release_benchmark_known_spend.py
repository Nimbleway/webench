"""`webench release benchmark` takes what the first tool's judging is known to have cost off the cap its tools share,
also when one of its costs isn't known. Offline: a fake judge, fake vendors, made-up prices."""

from pathlib import Path

import pytest

from tests.benchmark_fakes import ENV, benchmark_runtime, write_settings
from tests.fixtures import SCORER
from tests.judge_fakes import FakeJudge
from tests.troubled_judge_fakes import PRICES, TroubledJudge
from tests.v2_root import install_v2
from tests.vendor_fakes import FakeRouter, research_response, search_response
from webench import api
from webench.api.release_benchmark import BenchmarkOutcome
from webench.models import Verdict
from webench.store import RunFolder, read_jsonl


@pytest.fixture
def two_tools(tmp_path: Path) -> Path:
    """A repo root whose benchmark asks 6 search questions of one vendor config, then 6 research questions of one."""
    install_v2(tmp_path / "data_sets", rows=3)
    wanted = [('vendor = "exa"', 'tool = "search"'), ('vendor = "parallel"', 'tool = "research"')]

    def keep(block: str) -> bool:
        return 'tier = "low"' in block and any(vendor in block and tool in block for vendor, tool in wanted)

    suites = 'suites = { search = "v2-search", research = "v2-research" }'
    write_settings(tmp_path, keep, f"{suites}\njudge_estimate_usd = 0.01")
    return tmp_path


def run_benchmark(root: Path, judge: FakeJudge, max_usd: float) -> BenchmarkOutcome:
    """The benchmark with 1 judge worker. Its 12 answers cost $1.50 to ask: $0.125 each, the search ones half for the
    vendor and half for the answer writer."""
    searched, researched = search_response(), research_response()
    searched.cost_usd, researched.cost_usd = 0.0625, 0.125
    router = FakeRouter(search_returns=searched, research_returns=researched)
    runtime = benchmark_runtime(router, writer_usd=0.0625, judge=judge, price=lambda model, *tokens: PRICES.get(model))
    request = api.BenchmarkRequest(out=Path("bench"), max_usd=max_usd, release=Path("release.toml"), workers=1)
    return api.benchmark(root, request, ENV, runtime)


def verdicts(run: Path) -> list[Verdict]:
    return read_jsonl(RunFolder(run).verdicts(SCORER), Verdict)


def judged_per_tool(out: BenchmarkOutcome) -> tuple[int, int]:
    """How many search and how many research answers have a verdict in the benchmark's folder."""
    search, research = (out.out / out.cost.tools[tool].run for tool in ("search", "research"))
    return len(verdicts(search)), len(verdicts(research))


@pytest.mark.parametrize(
    ("cap", "research_judged", "spent_usd"), [(5.5, 0, 5.5), (5.75, 1, 6.25), (7.0, 2, 7.0), (7.25, 3, 7.75)]
)
def test_the_second_tools_judging_gets_only_what_the_firsts_known_spend_leaves(
    two_tools: Path, cap: float, research_judged: int, spent_usd: float
) -> None:
    """$1.50 of answers and $4.00 known of the first judging: past the cap by at most the one answer in flight."""
    out = run_benchmark(two_tools, TroubledJudge({1: "scoring raises"}), max_usd=cap)
    assert judged_per_tool(out) == (6, research_judged)
    assert out.spent_usd == spent_usd


def test_a_cap_the_first_judging_used_up_leaves_the_second_none(two_tools: Path) -> None:
    out = run_benchmark(two_tools, TroubledJudge({1: "scoring raises"}), max_usd=4.0)
    assert judged_per_tool(out) == (4, 0)
    assert out.spent_usd == 4.0


def test_the_benchmarks_spend_holds_every_judgings_known_spend(two_tools: Path) -> None:
    out = run_benchmark(two_tools, TroubledJudge({1: "scoring raises", 12: "scoring raises"}), max_usd=100)
    assert judged_per_tool(out) == (6, 6)
    assert out.spent_usd == 9.5


def test_a_benchmark_whose_costs_are_all_known_keeps_to_its_cap_as_before(two_tools: Path) -> None:
    out = run_benchmark(two_tools, TroubledJudge(), max_usd=7.5)
    assert judged_per_tool(out) == (6, 2)
    assert out.spent_usd == 7.5
