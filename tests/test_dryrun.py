"""The dry run: counts and estimates, no billed call."""

from pathlib import Path

import pytest

from tests.fixtures import WRITER, config, prompts
from tests.runner_fakes import OK, FakeHistory, FakeKeys, FakePrices, run_paths
from webench.config import VendorConfig
from webench.dry_run.report import dry_run
from webench.runner.plan import PlannedCalls, VendorCall

EXA, TAVILY, YOU = config("exa.search@high"), config("tavily.search@high"), config("you.search@high")
HASHES = {EXA.name: "h-exa", TAVILY.name: "h-tavily", YOU.name: "h-you"}


def make_plan(tmp_path: Path, configs: list[VendorConfig], n: int = 5) -> PlannedCalls:
    calls = [VendorCall(p, c, HASHES[c.name], "new") for p in prompts(n) for c in configs]
    return PlannedCalls(run=run_paths(tmp_path), calls=calls, already_final=0)


def test_dry_run_makes_no_calls(tmp_path: Path) -> None:
    p, keys = make_plan(tmp_path, [EXA, TAVILY]), FakeKeys()
    report = dry_run(p, history=FakeHistory(), prices=FakePrices(), key_checker=keys)
    assert report.total_calls == len(p.calls) == 10
    assert report.answer_writer_calls == 10
    assert {(line.vendor_config, line.calls) for line in report.lines} == {
        ("exa.search@high", 5),
        ("tavily.search@high", 5),
    }
    assert sorted(keys.checked) == ["exa.search@high", "tavily.search@high"]


def test_dry_run_counts_a_config_with_no_key_like_any_other(tmp_path: Path) -> None:
    """The run doesn't start without the key, so the totals are what it costs once it can."""
    plan, prices = make_plan(tmp_path, [EXA, YOU]), FakePrices({("exa", "search", "high"): 0.01})
    report = dry_run(plan, history=FakeHistory(), prices=prices, key_checker=FakeKeys({"exa": "missing"}))
    assert (report.total_calls, report.answer_writer_calls) == (10, 10)
    assert report.total_est_cost_usd == pytest.approx(5 * 0.01 + 10 * 0.002)


def test_dry_run_estimates_from_past_runs_then_prices(tmp_path: Path) -> None:
    history = FakeHistory(costs={"h-exa": 0.01, "h-tavily": 0.5}, latencies={"h-exa": 2.0})
    prices = FakePrices({("tavily", "search", "high"): 0.9, ("you", "search", "high"): 0.008})
    report = dry_run(
        make_plan(tmp_path, [EXA, TAVILY, YOU]),
        history=history,
        prices=prices,
        key_checker=FakeKeys(),
        per_vendor_concurrency={"exa": 5},
    )
    lines = {line.vendor_config: line for line in report.lines}

    assert lines["exa.search@high"].est_cost_source == "past runs"
    assert lines["exa.search@high"].est_cost_usd == pytest.approx(0.05)
    assert lines["exa.search@high"].est_seconds == pytest.approx(2.0)  # 2 s x 5 calls / 5 at a time
    assert lines["tavily.search@high"].est_cost_source == "past runs"  # past runs win over prices
    assert lines["tavily.search@high"].est_cost_usd == pytest.approx(2.5)
    assert lines["you.search@high"].est_cost_source == "webrouter prices"
    assert lines["you.search@high"].est_cost_usd == pytest.approx(0.04)
    assert report.answer_writer_est_cost_usd == pytest.approx(15 * 0.002)
    assert report.answer_writer_est_cost_source == "past runs"

    none = dry_run(make_plan(tmp_path / "b", [YOU]), history=FakeHistory(), prices=FakePrices(), key_checker=FakeKeys())
    assert (none.lines[0].est_cost_source, none.lines[0].est_cost_usd) == ("none", None)


def test_dry_run_prices_the_answer_writer_from_tokens_without_history(tmp_path: Path) -> None:
    plan, prices = make_plan(tmp_path, [EXA]), FakePrices({("exa", "search", "high"): 0.017}, answer_writer=0.03)
    report = dry_run(
        plan, history=FakeHistory(answer_writer=None), prices=prices, key_checker=FakeKeys(), answer_writer=WRITER
    )
    assert report.answer_writer_est_cost_source == "litellm token prices"
    assert report.answer_writer_est_cost_usd == pytest.approx(5 * 0.03)
    assert report.total_est_cost_usd == pytest.approx(5 * 0.017 + 5 * 0.03)

    unpriced = dry_run(
        plan, history=FakeHistory(answer_writer=None), prices=FakePrices(), key_checker=FakeKeys(), answer_writer=WRITER
    )
    assert (unpriced.answer_writer_est_cost_usd, unpriced.answer_writer_est_cost_source) == (None, "none")


def test_dry_run_counts_a_reused_search_as_an_answer_writer_call_only(tmp_path: Path) -> None:
    """A search that reuses its saved results calls the answer writer only: no vendor call, no vendor cost."""
    q1, q2 = prompts(2)
    p = PlannedCalls(
        run=run_paths(tmp_path),
        calls=[VendorCall(q1, EXA, "h-exa", "new"), VendorCall(q2, EXA, "h-exa", "our_error", saved_results=OK)],
        already_final=0,
    )
    report = dry_run(p, history=FakeHistory(costs={"h-exa": 0.01}), prices=FakePrices(), key_checker=FakeKeys())
    assert report.lines[0].calls == 1
    assert report.lines[0].est_cost_usd == 0.01
    assert report.answer_writer_calls == 2
