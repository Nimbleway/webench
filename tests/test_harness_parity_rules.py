"""Rule kinds and rule sets for parity with the earlier research harness gates and verdicts: every question asked,
flagged stand-in prices, stopped runs, one vendor only, the time budget told, stopped and median-latency comparisons,
paired quality with a minimum of pairs and unjudged answers as 0, the spend over all runs, runs read as pairs of
setups and pooled over them, and the shipped rule sets with the originals' thresholds."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import T0, agent_response, model_turn, verdict, web_call
from tests.harness_fakes import (
    TIMEOUT_ERROR,
    add_verdict,
    checked,
    folder_of,
    harness_answer,
    init_event,
    noisy_lines,
    outcomes,
    process_result,
    result_event,
    run_of,
    server_config,
    store,
    told_time,
)
from webench.errors import MismatchedRuns
from webench.harness.answer import answer_line
from webench.harness.calls import CallRecord
from webench.harness.rule_kinds import RuleSet
from webench.harness.rules import load_rule_sets
from webench.harness.run import HarnessAnswer, HarnessRun, load_run
from webench.hashing import agent_config_hash
from webench.models import AgentConfig
from webench.validation.records import responses_of

ROOT = Path(__file__).resolve().parents[1]


def rules_of(*rules: dict[str, Any], pairs: bool = False) -> RuleSet:
    """A rule set read as harness_rules.toml is read; ``pairs`` only when set, so a plain set needs no new field."""
    fields: dict[str, Any] = {"name": "parity-set", "description": "a set for this test", "rules": list(rules)}
    if pairs:
        fields["pairs"] = True
    return RuleSet.model_validate(fields)


def test_all_asked_needs_every_question_any_run_asked(tmp_path: Path) -> None:
    every = run_of(
        tmp_path, "every", server_config("nimble-mcp"), [harness_answer(p) for p in ("s1", "s2", "e1", "r1")]
    )
    missing_one = run_of(
        tmp_path, "missing", server_config("webrouter-mcp"), [harness_answer(p) for p in ("s1", "s2", "e1")]
    )
    failed_counts = run_of(
        tmp_path,
        "failed",
        server_config("webrouter-mcp", tag=".failed"),
        [harness_answer(p) for p in ("s1", "s2", "e1")]
        + [harness_answer("r1", status="vendor_error", error=TIMEOUT_ERROR)],
    )

    results = checked(rules_of({"kind": "all_asked"}), [every, missing_one, failed_counts])

    assert outcomes(results) == [
        ("all_asked", every.folder.name, True),
        ("all_asked", missing_one.folder.name, False),
        ("all_asked", failed_counts.folder.name, True),
    ]
    assert "1" in results[1].detail


def flagged_folder(tmp_path: Path, name: str, agent: AgentConfig, plain_usd: float, flagged_usd: float) -> Path:
    """s1 with one listed-price call, s2 with one flagged stand-in call, both through answer_line as a run stores
    them."""
    path = folder_of(tmp_path, name, agent)
    stream = noisy_lines(init_event(), result_event())
    listed = CallRecord(
        tool="nimble_search", args={"query": "q"}, price_usd=plain_usd, how="list_price", provider="nimble"
    )
    stand_in = CallRecord(
        tool="nimble_map", args={"url": "https://a.example"}, price_usd=flagged_usd, how="map (stand-in)", flagged=True
    )
    for prompt_id, record in (("s1", listed), ("s2", stand_in)):
        line = answer_line(prompt_id, "claude-code", "nimble", process_result(stream), [record], None)
        store(path, *responses_of(line, agent, agent_config_hash(agent), started_at=T0, redact=str))
    return path


def test_flagged_share_reads_flagged_stand_in_prices_from_the_stored_web_calls(tmp_path: Path) -> None:
    stand_in = CallRecord(tool="nimble_map", args={}, price_usd=0.5, how="map (stand-in)", flagged=True)
    line = answer_line(
        "s2", "claude-code", "nimble", process_result(noisy_lines(init_event(), result_event())), [stand_in], None
    )
    assert [getattr(call, "flagged", None) for call in line.calls] == [True]
    nimble = server_config("nimble-mcp")
    stored = responses_of(line, nimble, agent_config_hash(nimble), started_at=T0, redact=str)
    assert [getattr(step, "flagged", None) for step in stored[-1].steps if step.kind == "web_call"] == [True]

    at_limit = load_run(flagged_folder(tmp_path, "at-limit", server_config("nimble-mcp", tag=".at"), 4.5, 0.5))
    over = load_run(flagged_folder(tmp_path, "over", server_config("nimble-mcp", tag=".over"), 4.0, 0.5))

    results = checked(rules_of({"kind": "flagged_share", "max": 0.10}), [at_limit, over])

    assert outcomes(results) == [
        ("flagged_share", at_limit.folder.name, True),
        ("flagged_share", over.folder.name, False),
    ]


def test_stopped_share_counts_answers_stopped_at_their_time_limit(tmp_path: Path) -> None:
    def stopped(prompt_id: str) -> HarnessAnswer:
        return harness_answer(prompt_id, status="vendor_error", error=TIMEOUT_ERROR, quality=0.0)

    one_of_five = [stopped("a0"), harness_answer("a1"), harness_answer("a2"), harness_answer("a3")] + [
        harness_answer("a4", status="vendor_error", error="isolation: used WebSearch", quality=0.0)
    ]
    two_of_five = [stopped("b0"), stopped("b1"), harness_answer("b2"), harness_answer("b3"), harness_answer("b4")]
    first = run_of(tmp_path, "first", server_config("nimble-mcp"), one_of_five)
    later = run_of(tmp_path, "later", server_config("webrouter-mcp"), two_of_five)

    results = checked(rules_of({"kind": "stopped_share", "max": 0.2}), [first, later])

    assert outcomes(results) == [
        ("stopped_share", first.folder.name, True),
        ("stopped_share", later.folder.name, False),
    ]


def test_only_vendor_needs_every_web_call_served_by_that_vendor(tmp_path: Path) -> None:
    only_nimble = server_config("webrouter-nimble-only")
    clean_path = folder_of(tmp_path, "clean", only_nimble)
    store(
        clean_path,
        agent_response(
            "s1",
            only_nimble,
            steps=[model_turn(), web_call("search", served_by="nimble"), web_call("extract", served_by="nimble")],
        ),
        agent_response("s2", only_nimble, steps=[model_turn(), web_call("search", served_by=None, error="refused")]),
    )
    leaked = server_config("webrouter-nimble-only", tag=".leaked")
    leaked_path = folder_of(tmp_path, "leaked", leaked)
    store(
        leaked_path,
        agent_response("s1", leaked, steps=[model_turn(), web_call("search", served_by="nimble")]),
        agent_response(
            "e1",
            leaked,
            steps=[model_turn(), web_call("extract", served_by="nimble"), web_call("extract", served_by="liteparse")],
        ),
    )
    clean, dirty = load_run(clean_path), load_run(leaked_path)

    results = checked(rules_of({"kind": "only_vendor", "vendor": "nimble"}), [clean, dirty])

    assert outcomes(results) == [("only_vendor", clean.folder.name, True), ("only_vendor", dirty.folder.name, False)]
    assert "1" in results[1].detail


def test_time_budget_told_needs_the_config_to_tell_the_time_budget(tmp_path: Path) -> None:
    told = run_of(tmp_path, "told", told_time("nimble-mcp", time_budget="told"), [harness_answer("s1")])
    told_too = run_of(tmp_path, "told-too", told_time("webrouter-mcp", time_budget="told"), [harness_answer("s1")])
    untold = run_of(
        tmp_path, "untold", told_time("webrouter-mcp", time_budget="none", tag=".x"), [harness_answer("s1")]
    )

    results = checked(rules_of({"kind": "time_budget_told"}), [told, told_too, untold])

    assert [(r.rule, r.subject, r.passed) for r in results] == [
        ("time_budget_told", told.folder.name, True),
        ("time_budget_told", told_too.folder.name, True),
        ("time_budget_told", untold.folder.name, False),
    ]
    assert all(r.detail.strip() for r in results)


def test_stopped_vs_first_allows_the_later_run_its_points_over_the_first(tmp_path: Path) -> None:
    def run(name: str, agent: AgentConfig, stopped: int) -> HarnessRun:
        answers = [
            harness_answer(f"p{i}", status="vendor_error", error=TIMEOUT_ERROR, quality=0.0)
            if i < stopped
            else harness_answer(f"p{i}", status="vendor_error", error="vendor_error: boom", quality=0.0)
            if i == 3
            else harness_answer(f"p{i}")
            for i in range(4)
        ]
        return run_of(tmp_path, name, agent, answers)

    first = run("first", server_config("nimble-mcp"), 1)  # 25% stopped
    plus_25 = run("plus-25", server_config("webrouter-mcp"), 2)  # 50%; its other failure isn't a stop
    plus_50 = run("plus-50", server_config("webrouter-mcp", tag=".b"), 3)  # 75%
    arrow = f"{first.folder.name} -> "

    results = checked(rules_of({"kind": "stopped_vs_first", "max_points": 25.0}), [first, plus_25, plus_50])
    assert outcomes(results) == [
        ("stopped_vs_first", arrow + plus_25.folder.name, True),
        ("stopped_vs_first", arrow + plus_50.folder.name, False),
    ]
    none_more = checked(rules_of({"kind": "stopped_vs_first", "max_points": 0.0}), [first, plus_25])
    assert outcomes(none_more) == [("stopped_vs_first", arrow + plus_25.folder.name, False)]


def test_p50_ratio_compares_median_latency_over_all_answers(tmp_path: Path) -> None:
    def timed(latencies: Sequence[float], failed_last: bool = False) -> list[HarnessAnswer]:
        rows = [harness_answer(f"p{i}", latency_s=latency) for i, latency in enumerate(latencies)]
        if failed_last:
            rows[-1] = harness_answer(
                f"p{len(rows) - 1}", status="vendor_error", error=TIMEOUT_ERROR, quality=0.0, latency_s=latencies[-1]
            )
        return rows

    # over all answers the first run's median is 25 s (20 s over its ok answers alone)
    first = run_of(tmp_path, "first", server_config("nimble-mcp"), timed([10.0, 20.0, 30.0, 100.0], failed_last=True))
    twice = run_of(tmp_path, "twice", server_config("webrouter-mcp"), timed([40.0, 50.0, 60.0]))  # median 50: 2.0x
    over = run_of(tmp_path, "over", server_config("webrouter-mcp", tag=".over"), timed([40.0, 50.5, 60.0]))  # 2.02x
    arrow = f"{first.folder.name} -> "

    results = checked(rules_of({"kind": "p50_ratio", "max": 2.0}), [first, twice, over])

    assert outcomes(results) == [
        ("p50_ratio", arrow + twice.folder.name, True),
        ("p50_ratio", arrow + over.folder.name, False),
    ]


def test_paired_quality_takes_min_pairs_resamples_and_unjudged_as_zero(tmp_path: Path) -> None:
    first = run_of(
        tmp_path, "first", server_config("nimble-mcp"), [harness_answer(f"p{i}", quality=0.5) for i in range(5)]
    )
    later = run_of(
        tmp_path,
        "later",
        server_config("webrouter-mcp"),
        [harness_answer(f"p{i}", quality=0.75) for i in range(4)] + [harness_answer("p4")],  # p4 answered, not judged
    )
    arrow = f"{first.folder.name} -> {later.folder.name}"

    def check(**bounds: Any) -> list[tuple[str, str, bool]]:
        return outcomes(checked(rules_of({"kind": "paired_quality", **bounds}), [first, later]))

    assert check(min_mean=0.25) == [("paired_quality", arrow, True)]  # 4 pairs, p4 left out
    assert check(min_mean=0.25, min_pairs=4) == [("paired_quality", arrow, True)]
    assert check(min_mean=0.0, min_pairs=5) == [("paired_quality", arrow, False)]
    # p4 counts 0: diffs +0.25 x4 and -0.5, mean 0.1 over 5 pairs
    assert check(min_mean=0.1, min_pairs=5, unjudged_as_zero=True) == [("paired_quality", arrow, True)]
    assert check(min_mean=0.11, min_pairs=5, unjudged_as_zero=True) == [("paired_quality", arrow, False)]
    zero = checked(rules_of({"kind": "paired_quality", "min_mean": 0.0, "unjudged_as_zero": True}), [first, later])
    assert "5" in zero[0].detail

    failed = run_of(
        tmp_path,
        "failed",
        server_config("webrouter-mcp", tag=".failed"),
        [harness_answer(f"p{i}", quality=0.75) for i in range(4)]
        + [harness_answer("p4", status="vendor_error", error=TIMEOUT_ERROR, quality=0.0)],
    )
    counted = checked(
        rules_of({"kind": "paired_quality", "min_mean": 0.1, "min_pairs": 5, "unjudged_as_zero": True}), [first, failed]
    )
    assert outcomes(counted) == [("paired_quality", f"{first.folder.name} -> {failed.folder.name}", True)]

    # seed 0: the 95% CI's lower bound is 0.23125 at 2000 resamples and 0.225 at 4000
    gains = [0.9, 0.1, 0.35, 0.6, 0.05, 0.8, 0.45, 0.2]
    base = run_of(
        tmp_path,
        "base",
        server_config("nimble-mcp", tag=".base"),
        [harness_answer(f"q{i}", quality=0.0) for i in range(8)],
    )
    gained = run_of(
        tmp_path,
        "gained",
        server_config("webrouter-mcp", tag=".gained"),
        [harness_answer(f"q{i}", quality=g) for i, g in enumerate(gains)],
    )
    gain_arrow = f"{base.folder.name} -> {gained.folder.name}"
    default = rules_of({"kind": "paired_quality", "min_ci_lower": 0.228})
    assert outcomes(checked(default, [base, gained])) == [("paired_quality", gain_arrow, True)]
    original = rules_of({"kind": "paired_quality", "min_ci_lower": 0.228, "resamples": 4000})
    assert outcomes(checked(original, [base, gained])) == [("paired_quality", gain_arrow, False)]


def spend_folder(tmp_path: Path, name: str, agent: AgentConfig, answers: Sequence[tuple[str, float, float]]) -> Path:
    """Each (prompt id, model cost, web cost) an ok answer, with a superseded answer of 10 + 10 before it."""
    path = folder_of(tmp_path, name, agent)
    for prompt_id, model_usd, web_usd in answers:
        superseded = agent_response(prompt_id, agent, steps=[model_turn(10.0), web_call("search", 10.0)])
        final = agent_response(prompt_id, agent, steps=[model_turn(model_usd), web_call("search", web_usd)])
        store(path, superseded, final)
    return path


def test_max_spend_usd_sums_models_web_and_judge_over_every_attempt_of_every_run(tmp_path: Path) -> None:
    nimble = server_config("nimble-mcp")
    first_path = folder_of(tmp_path, "first", nimble)
    judged = agent_response("s1", nimble, steps=[model_turn(1.0), web_call("search", 0.5)])
    unknown_judge_cost = agent_response("s2", nimble, steps=[model_turn(0.5), web_call("search", 0.25)])
    failed = agent_response("e1", nimble, status="vendor_error", steps=[model_turn(0.25), web_call("search", 0.0)])
    superseded = agent_response("r1", nimble, steps=[model_turn(8.0), web_call("research", 8.0)])
    final = agent_response("r1", nimble, status="vendor_error", steps=[model_turn(0.0), web_call("search", 0.0)])
    store(first_path, judged, unknown_judge_cost, failed, superseded, final)
    add_verdict(first_path, verdict(judged).model_copy(update={"cost_usd": 0.25}))
    add_verdict(first_path, verdict(unknown_judge_cost))  # cost unknown: the estimate stands in
    add_verdict(first_path, verdict(superseded).model_copy(update={"cost_usd": 4.0}))  # spent, though superseded

    webrouter = server_config("webrouter-mcp")
    later_path = folder_of(tmp_path, "later", webrouter)
    later_judged = agent_response("s1", webrouter, steps=[model_turn(2.0), web_call("search", 1.0)])
    store(later_path, later_judged)
    add_verdict(later_path, verdict(later_judged).model_copy(update={"cost_usd": 0.5}))
    runs = [load_run(first_path), load_run(later_path)]

    # first: 1 + 0.5 + 0.25 judge, 0.5 + 0.25 + 0.125 estimated judge, 0.25 failed, 8 + 8 + 4 judge superseded
    # = 22.875; later: 3.5
    def spend(limit: float) -> list[tuple[str, bool]]:
        found = checked(rules_of({"kind": "max_spend_usd", "max": limit, "judge_estimate_usd": 0.125}), runs)
        assert len(found) == 1
        assert any(char.isdigit() for char in found[0].detail)
        return [(r.rule, r.passed) for r in found]

    assert spend(26.375) == [("max_spend_usd", True)]
    assert spend(26.25) == [("max_spend_usd", False)]

    spread = [load_run(spend_folder(tmp_path, "spread", server_config("webrouter-mcp", tag=".s"), [("s1", 1.0, 2.0)]))]
    assert [
        (r.rule, r.passed)
        for r in checked(rules_of({"kind": "max_spend_usd", "max": 23.0, "judge_estimate_usd": 0.03}), spread)
    ] == [("max_spend_usd", True)]
    assert [
        (r.rule, r.passed)
        for r in checked(rules_of({"kind": "max_spend_usd", "max": 22.875, "judge_estimate_usd": 0.03}), spread)
    ] == [("max_spend_usd", False)]


def test_pairs_read_runs_as_setups_and_pooled_rules_take_every_pair_together(tmp_path: Path) -> None:
    def quality_run(name: str, agent: AgentConfig, value: float) -> HarnessRun:
        return run_of(tmp_path, name, agent, [harness_answer(f"p{i}", quality=value) for i in range(3)])

    cc_first = quality_run("cc-first", server_config("nimble-mcp"), 0.5)
    cc_later = quality_run("cc-later", server_config("webrouter-mcp"), 0.75)  # +0.25
    codex_first = quality_run("codex-first", server_config("nimble-mcp", harness="codex", model="gpt-6.2-sol"), 0.5)
    codex_later = quality_run(
        "codex-later", server_config("webrouter-mcp", harness="codex", model="gpt-6.2-sol"), 0.375
    )  # -0.125
    runs = [cc_first, cc_later, codex_first, codex_later]
    cc_arrow = f"{cc_first.folder.name} -> {cc_later.folder.name}"
    codex_arrow = f"{codex_first.folder.name} -> {codex_later.folder.name}"

    with pytest.raises(MismatchedRuns):
        checked(rules_of({"kind": "paired_quality", "min_mean": 0.0}), runs)

    per_pair = rules_of({"kind": "paired_quality", "min_mean": 0.0625}, pairs=True)
    assert outcomes(checked(per_pair, runs)) == [
        ("paired_quality", cc_arrow, True),
        ("paired_quality", codex_arrow, False),
    ]
    pooled = rules_of({"kind": "paired_quality", "min_mean": 0.0625, "pooled": True}, pairs=True)
    assert outcomes(checked(pooled, runs)) == [("paired_quality", "pooled", True)]  # mean 0.0625 over 6
    pooled_higher = rules_of({"kind": "paired_quality", "min_mean": 0.07, "pooled": True}, pairs=True)
    assert outcomes(checked(pooled_higher, runs)) == [("paired_quality", "pooled", False)]

    def timed_run(name: str, agent: AgentConfig, latencies: Sequence[float]) -> HarnessRun:
        return run_of(tmp_path, name, agent, [harness_answer(f"t{i}", latency_s=s) for i, s in enumerate(latencies)])

    timed = [
        timed_run("cc-first-t", server_config("nimble-mcp", tag=".t"), [10.0, 30.0]),
        timed_run("cc-later-t", server_config("webrouter-mcp", tag=".t"), [20.0, 40.0]),  # 1.5x
        timed_run("codex-first-t", server_config("nimble-mcp", harness="codex", tag=".t"), [50.0, 70.0]),
        timed_run("codex-later-t", server_config("webrouter-mcp", harness="codex", tag=".t"), [100.0, 140.0]),  # 2x
    ]
    # pooled: median 70 over the later answers, 40 over the first ones: 1.75x
    p50_pooled = rules_of({"kind": "p50_ratio", "max": 1.75, "pooled": True}, pairs=True)
    assert outcomes(checked(p50_pooled, timed)) == [("p50_ratio", "pooled", True)]
    p50_tight = rules_of({"kind": "p50_ratio", "max": 1.7, "pooled": True}, pairs=True)
    assert outcomes(checked(p50_tight, timed)) == [("p50_ratio", "pooled", False)]
    p50_each = rules_of({"kind": "p50_ratio", "max": 1.75}, pairs=True)
    assert [r.passed for r in checked(p50_each, timed)] == [True, False]

    with pytest.raises(MismatchedRuns):  # a pair's two runs still share harness and model
        checked(per_pair, [cc_first, codex_later, codex_first, cc_later])
    codex_in_other_suite = [
        run_of(
            tmp_path,
            f"codex-{side}-suite",
            server_config(server, harness="codex", model="gpt-6.2-sol", tag=".suite"),
            [harness_answer("p0", quality=0.5)],
            suite="other-suite",
        )
        for side, server in (("first", "nimble-mcp"), ("later", "webrouter-mcp"))
    ]
    with pytest.raises(MismatchedRuns):  # suite and scorer hold across every pair, not only within one
        checked(per_pair, [cc_first, cc_later, *codex_in_other_suite])


def fields_of(rule: object, expected: dict[str, Any]) -> dict[str, Any]:
    dumped = rule.model_dump()  # type: ignore[attr-defined]
    return {key: dumped.get(key) for key in expected}


def holds(rules: Sequence[object], *expected: dict[str, Any]) -> None:
    """Each expected rule is one of ``rules`` with those field values (other fields free)."""
    for wanted in expected:
        assert any(fields_of(rule, wanted) == wanted for rule in rules), (wanted, rules)


def test_shipped_rule_sets_hold_the_originals_rules_and_thresholds() -> None:
    shipped = load_rule_sets(ROOT / "harness_rules.toml")

    health = shipped["harness-health"].rules
    assert sorted(rule.kind for rule in health) == sorted(
        [
            "all_asked",
            "answered_share",
            "judged_share",
            "no_isolation_breaks",
            "no_nimble_evidence",
            "budget_kept",
            "budget_kept",
            "flagged_share",
        ]
    )
    holds(health, {"kind": "all_asked"}, {"kind": "flagged_share", "max": 0.10})

    for stage, limit in (("pilot", 150.0), ("half", 1350.0), ("full", 2900.0)):
        spend = shipped[f"harness-spend-{stage}"].rules
        assert [fields_of(rule, {"kind": "", "max": 0.0, "judge_estimate_usd": 0.0}) for rule in spend] == [
            {"kind": "max_spend_usd", "max": limit, "judge_estimate_usd": 0.03}
        ]

    direction = shipped["harness-direction"].rules
    assert len(direction) == 1
    holds(
        direction,
        {
            "kind": "paired_quality",
            "min_mean": None,
            "min_ci_lower": None,
            "min_ci_upper": 0.0,
            "min_pairs": 5,
            "resamples": 4000,
            "unjudged_as_zero": True,
        },
    )

    deep = {"methods": ["research", "browse"], "verticals": ["research", "browse"]}
    pooled_quality = {"kind": "paired_quality", "pooled": True, "min_mean": 0.0, "resamples": 4000}
    wording = shipped["webrouter-021-wording"]
    assert getattr(wording, "pairs", None) is True
    assert sorted(rule.kind for rule in wording.rules) == ["paired_quality", "share_rises"]
    holds(
        wording.rules,
        {"kind": "share_rises", **deep, "min_points": 20.0, "pooled": True},
        {**pooled_quality, "min_ci_lower": -0.03, "unjudged_as_zero": True},
    )

    v022 = shipped["webrouter-022"]
    assert getattr(v022, "pairs", None) is True
    holds(
        v022.rules,
        {"kind": "share_rises", **deep, "min_points": 15.0, "pooled": True},
        {**pooled_quality, "min_ci_lower": -0.015, "unjudged_as_zero": True},
        {"kind": "paired_quality", "pooled": False, "min_ci_upper": 0.0, "resamples": 4000, "unjudged_as_zero": True},
        {"kind": "p50_ratio", "max": 2.0, "pooled": True},
    )

    v023 = shipped["webrouter-023"]
    assert getattr(v023, "pairs", None) is True
    holds(
        v023.rules,
        {"kind": "all_asked"},
        {"kind": "judged_share", "min": 1.0},
        {"kind": "stopped_vs_first", "max_points": 0.0, "pooled": True},
        {**pooled_quality, "min_ci_lower": -0.015, "unjudged_as_zero": True},
        {"kind": "p50_ratio", "max": 1.1, "pooled": True},
    )

    time_pilot = shipped["harness-time-pilot"]
    assert getattr(time_pilot, "pairs", None) is True
    holds(
        time_pilot.rules,
        {"kind": "all_asked"},
        {"kind": "judged_share", "min": 1.0},
        {"kind": "time_budget_told"},
        {"kind": "stopped_share", "max": 0.2},
        {"kind": "stopped_vs_first", "max_points": 10.0, "pooled": True},
        {"kind": "max_spend_usd", "max": 60.0, "judge_estimate_usd": 0.0},
    )

    nimble_only = shipped["harness-nimble-only-pilot"]
    assert getattr(nimble_only, "pairs", None) is True
    holds(
        nimble_only.rules,
        {"kind": "all_asked"},
        {"kind": "judged_share", "min": 1.0},
        {"kind": "only_vendor", "vendor": "nimble"},
        {"kind": "stopped_share", "max": 0.2},
        {"kind": "max_spend_usd", "max": 30.0, "judge_estimate_usd": 0.0},
    )


def test_max_spend_counts_every_attempt_and_every_verdict(tmp_path: Path) -> None:
    agent = server_config("webrouter-mcp")
    path = spend_folder(tmp_path, "spend", agent, [("s1", 1.0, 2.0)])  # superseded 10 + 10, then 1 + 2
    superseded = agent_response("s2", agent, steps=[model_turn(None), web_call("search", 0.5)])
    final = agent_response("s2", agent, steps=[model_turn(0.25), web_call("search", 0.25)])
    store(path, superseded, final)
    add_verdict(path, verdict(superseded).model_copy(update={"cost_usd": 4.0}))
    add_verdict(path, verdict(final))  # cost unknown: the estimate stands in
    runs = [load_run(path)]

    # 10 + 10 + 1 + 2 + 0.5 + 0.25 + 0.25 spent on attempts, 4 + 0.125 on verdicts
    def spend(limit: float) -> tuple[bool, str]:
        rule = {"kind": "max_spend_usd", "max": limit, "judge_estimate_usd": 0.125}
        (found,) = checked(rules_of(rule), runs)
        return found.passed, found.detail

    passed, detail = spend(28.125)
    assert passed
    assert "1 answers' model cost unknown, counted 0" in detail
    assert spend(28.0)[0] is False
