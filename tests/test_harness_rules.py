"""Named rule sets over harness runs (``harness_rules.toml``) and the paired report: reading a run folder's final
answers with their verdicts and budgets, each rule kind on both sides of its threshold, refusing runs that don't
pair, and the report's means, medians, paired differences and cost per web call method."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, get_args

import pytest

from tests.fixtures import SCORER, agent_response, model_turn, verdict, web_call
from tests.harness_fakes import (
    TIMEOUT_ERROR,
    add_verdict,
    checked,
    folder_of,
    harness_answer,
    outcomes,
    run_of,
    server_config,
    store,
)
from webench.errors import InvalidHarnessSettings, MismatchedRuns, NoVerdictsFromScorer
from webench.harness.arms import QuestionBudget
from webench.harness.budgets import BUDGETS_FILE, BudgetsFile, Typical
from webench.harness.pairs import run_pairs
from webench.harness.report import MethodCost, paired_report
from webench.harness.rule_kinds import (
    AnsweredShare,
    BudgetKept,
    JudgedShare,
    NoIsolationBreaks,
    NoNimbleEvidence,
    PairedQuality,
    Rule,
    RuleSet,
    ShareRises,
)
from webench.harness.rules import OVER_ALL_RUNS, PAIRED, PER_RUN, load_rule_sets
from webench.harness.run import HarnessAnswer, HarnessRun, RunPair, Spend, load_run
from webench.models import AgentConfig
from webench.store import RunFolder, append_jsonl

ROOT = Path(__file__).resolve().parents[1]


def write_budgets(path: Path, costs: dict[str, float]) -> None:
    stored = BudgetsFile(
        source="/reference",
        cost_seed=1,
        time_seed=2,
        typical=Typical(cost_usd=0.5, time_s=60.0, answers=2),
        budgets={prompt_id: QuestionBudget(cost_usd=cost, time_s=60.0) for prompt_id, cost in costs.items()},
    )
    (path / BUDGETS_FILE).write_text(stored.model_dump_json())


def rule_set(*rules: Rule) -> RuleSet:
    return RuleSet(name="test-set", description="a set for this test", rules=list(rules))


def test_load_rule_sets_reads_the_shipped_sets_and_refuses_bad_files(tmp_path: Path) -> None:
    shipped = load_rule_sets(ROOT / "harness_rules.toml")

    assert {"harness-health", "harness-direction", "webrouter-021-wording"} <= shipped.keys()
    health = shipped["harness-health"]
    assert health.name == "harness-health"
    assert sorted(rule.kind for rule in health.rules) == sorted(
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
    assert AnsweredShare(kind="answered_share", min=0.9) in health.rules
    assert BudgetKept(kind="budget_kept", server="webrouter-mcp", slack=1.1, min_share=0.95) in health.rules
    assert [getattr(rule, "max", None) for rule in health.rules if rule.model_dump()["kind"] == "flagged_share"] == [
        0.10
    ]
    direction = shipped["harness-direction"].rules
    assert [rule.kind for rule in direction] == ["paired_quality"]
    assert {
        field: getattr(direction[0], field, None)
        for field in ("min_mean", "min_ci_lower", "min_ci_upper", "min_pairs", "resamples", "unjudged_as_zero")
    } == {
        "min_mean": None,
        "min_ci_lower": None,
        "min_ci_upper": 0.0,
        "min_pairs": 5,
        "resamples": 4000,
        "unjudged_as_zero": True,
    }
    wording = shipped["webrouter-021-wording"]
    assert getattr(wording, "pairs", None) is True
    assert [rule.kind for rule in wording.rules] == ["share_rises", "paired_quality"]
    rises, quality = wording.rules
    assert {field: getattr(rises, field, None) for field in ("methods", "verticals", "min_points", "pooled")} == {
        "methods": ["research", "browse"],
        "verticals": ["research", "browse"],
        "min_points": 20.0,
        "pooled": True,
    }
    assert {
        field: getattr(quality, field, None)
        for field in ("pooled", "min_mean", "min_ci_lower", "resamples", "unjudged_as_zero")
    } == {"pooled": True, "min_mean": 0.0, "min_ci_lower": -0.03, "resamples": 4000, "unjudged_as_zero": True}

    missing = tmp_path / "missing.toml"
    with pytest.raises(InvalidHarnessSettings, match="missing.toml"):
        load_rule_sets(missing)
    not_toml = tmp_path / "not_toml.toml"
    not_toml.write_text("[[rule_set]\nname = \n")
    with pytest.raises(InvalidHarnessSettings, match="not_toml.toml"):
        load_rule_sets(not_toml)
    unknown_kind = tmp_path / "unknown_kind.toml"
    unknown_kind.write_text('[[rule_set]]\nname = "x"\ndescription = "x"\nrules = [{ kind = "faster_answers" }]\n')
    with pytest.raises(InvalidHarnessSettings, match="unknown_kind.toml"):
        load_rule_sets(unknown_kind)
    unknown_field = tmp_path / "unknown_field.toml"
    unknown_field.write_text(
        '[[rule_set]]\nname = "x"\ndescription = "x"\nrules = [{ kind = "answered_share", min = 0.9, max = 1.0 }]\n'
    )
    with pytest.raises(InvalidHarnessSettings, match="unknown_field.toml"):
        load_rule_sets(unknown_field)


def told_folder(tmp_path: Path, told: AgentConfig) -> Path:
    """A cost-told run: s1 ok and judged (by exa), s2 ok and unscored, e1 an ok answer judged by nimble then a
    vendor_error that supersedes it, r1 a timeout."""
    path = folder_of(tmp_path, "told", told)
    folder = RunFolder(path)
    write_budgets(path, {"s1": 0.25, "s2": 0.5, "e1": 0.75, "r1": 1.25})
    judged = agent_response(
        "s1",
        told,
        steps=[
            model_turn(0.01, latency_s=3.0),
            web_call("search", 0.004),
            web_call("research", None),
            model_turn(0.02, latency_s=4.0),
        ],
    )
    unscored = agent_response(
        "s2", told, steps=[model_turn(None, latency_s=5.0), web_call("extract", 0.002), model_turn(0.01, latency_s=1.0)]
    )
    superseded = agent_response("e1", told, steps=[model_turn(0.5, latency_s=9.0), web_call("browse", 0.3)])
    failed = agent_response(
        "e1", told, status="vendor_error", steps=[model_turn(0.02, latency_s=2.0), web_call("search", 0.01)]
    )
    timed_out = agent_response(
        "r1", told, status="vendor_error", steps=[model_turn(0.04, latency_s=600.0), web_call("research", 0.2)]
    ).model_copy(update={"error": TIMEOUT_ERROR})
    for response in (judged, unscored, superseded, failed, timed_out):
        append_jsonl(folder.responses, response)
    add_verdict(path, verdict(judged, coverage=8.0, factual_accuracy=6.0).model_copy(update={"evidence_vendor": "exa"}))
    add_verdict(path, verdict(superseded, coverage=10.0).model_copy(update={"evidence_vendor": "nimble"}))
    return path


def without_methods(found: HarnessAnswer) -> dict[str, object]:
    return found.model_dump(exclude={"methods"})


def test_load_run_reads_each_final_answer_with_its_verdict_and_budget(tmp_path: Path) -> None:
    told = server_config("webrouter-mcp", cost_budget="told")
    path = told_folder(tmp_path, told)

    run = load_run(path)

    assert run.folder == path
    assert run.config == told
    assert run.scorer_version == SCORER
    assert sorted(run.answers) == ["e1", "r1", "s1", "s2"]
    common = {"error": None, "judged": False, "evidence_vendor": None}
    assert without_methods(run.answers["s1"]) == pytest.approx(
        common
        | {
            "prompt_id": "s1",
            "vertical": "search",
            "status": "ok",
            "quality": 0.7,
            "judged": True,
            "evidence_vendor": "exa",
            "web_cost_usd": 0.004,
            "model_cost_usd": 0.03,
            "latency_s": 7.0,
            "budget_usd": 0.25,
        }
    )
    assert run.answers["s1"].methods == ["search", "research"]
    assert without_methods(run.answers["s2"]) == pytest.approx(
        common
        | {
            "prompt_id": "s2",
            "vertical": "search",
            "status": "ok",
            "quality": None,
            "web_cost_usd": 0.002,
            "model_cost_usd": None,
            "latency_s": 6.0,
            "budget_usd": 0.5,
        }
    )
    assert run.answers["s2"].methods == ["extract"]
    assert without_methods(run.answers["e1"]) == pytest.approx(
        common
        | {
            "prompt_id": "e1",
            "vertical": "extract",
            "status": "vendor_error",
            "error": "vendor_error: boom",
            "quality": 0.0,
            "web_cost_usd": 0.01,
            "model_cost_usd": 0.02,
            "latency_s": 2.0,
            "budget_usd": 0.75,
        }
    )
    assert run.answers["e1"].methods == ["search"]
    assert without_methods(run.answers["r1"]) == pytest.approx(
        common
        | {
            "prompt_id": "r1",
            "vertical": "research",
            "status": "vendor_error",
            "error": TIMEOUT_ERROR,
            "quality": 0.0,
            "web_cost_usd": 0.2,
            "model_cost_usd": 0.04,
            "latency_s": 600.0,
            "budget_usd": 1.25,
        }
    )
    assert run.answers["r1"].methods == ["research"]
    assert load_run(path, scorer_version=SCORER).answers["s1"].judged is True

    plain = server_config("nimble-mcp")
    unjudged_path = folder_of(tmp_path, "plain", plain)
    write_budgets(unjudged_path, {"s1": 0.25})
    append_jsonl(RunFolder(unjudged_path).responses, agent_response("s1", plain))

    unjudged = load_run(unjudged_path)

    assert unjudged.scorer_version is None
    assert sorted(unjudged.answers) == ["s1"]
    only = unjudged.answers["s1"]
    assert (only.status, only.quality, only.judged, only.budget_usd) == ("ok", None, False, None)


def test_per_run_health_rules_pass_and_fail_at_their_thresholds(tmp_path: Path) -> None:
    def judged_ok(prompt_id: str) -> HarnessAnswer:
        return harness_answer(prompt_id, quality=0.8, judged=True)

    def unjudged_ok(prompt_id: str) -> HarnessAnswer:
        return harness_answer(prompt_id)

    def failed(prompt_id: str, status: str = "vendor_error") -> HarnessAnswer:
        return harness_answer(
            prompt_id, status=status, error=f"{status}: boom", quality=0.0 if status == "vendor_error" else None
        )

    nine_of_ten = [judged_ok(f"a{i}") for i in range(9)] + [failed("a9")]
    eight_of_ten = (
        [judged_ok(f"b{i}") for i in range(7)]
        + [unjudged_ok("b7")]
        + [failed("b8", "our_error"), failed("b9", "pending")]
    )
    nineteen_of_twenty_judged = (
        [judged_ok(f"c{i}") for i in range(19)] + [unjudged_ok("c19")] + [failed(f"c{i}") for i in range(20, 25)]
    )
    eighteen_of_twenty_judged = [judged_ok(f"d{i}") for i in range(18)] + [unjudged_ok("d18"), unjudged_ok("d19")]
    none_ok = [failed(f"e{i}") for i in range(3)]
    runs = [
        run_of(tmp_path, "a", server_config(tag=".a"), nine_of_ten),
        run_of(tmp_path, "b", server_config(tag=".b"), eight_of_ten),
        run_of(tmp_path, "c", server_config(tag=".c"), nineteen_of_twenty_judged),
        run_of(tmp_path, "d", server_config(tag=".d"), eighteen_of_twenty_judged),
        run_of(tmp_path, "e", server_config(tag=".e"), none_ok),
    ]
    names = [run.folder.name for run in runs]

    results = checked(
        rule_set(AnsweredShare(kind="answered_share", min=0.9), JudgedShare(kind="judged_share", min=0.95)), runs
    )

    assert outcomes(results) == [
        ("answered_share", names[0], True),
        ("answered_share", names[1], False),
        ("answered_share", names[2], False),
        ("answered_share", names[3], True),
        ("answered_share", names[4], False),
        ("judged_share", names[0], True),
        ("judged_share", names[1], False),
        ("judged_share", names[2], True),
        ("judged_share", names[3], False),
        ("judged_share", names[4], False),
    ]


def test_isolation_and_nimble_evidence_rules_catch_each_case(tmp_path: Path) -> None:
    clean = run_of(
        tmp_path,
        "clean",
        server_config(tag=".clean"),
        [
            harness_answer("s1", quality=0.9, judged=True, evidence_vendor="exa"),
            harness_answer("s2", status="vendor_error", error=TIMEOUT_ERROR, quality=0.0),
            harness_answer(
                "e1", status="vendor_error", error="vendor_error: isolation of the proxy failed", quality=0.0
            ),
            harness_answer("r1", vertical="research"),
        ],
    )
    broken = run_of(
        tmp_path,
        "broken",
        server_config(tag=".broken"),
        [
            harness_answer("s1", quality=0.9, judged=True, evidence_vendor="exa"),
            harness_answer("s2", status="vendor_error", error="isolation: used WebSearch", quality=0.0),
        ],
    )
    checked_by_nimble = run_of(
        tmp_path,
        "nimble",
        server_config(tag=".nimble"),
        [
            harness_answer("s1", quality=0.9, judged=True, evidence_vendor="exa"),
            harness_answer("s2", quality=0.7, judged=True, evidence_vendor="nimble"),
        ],
    )

    results = checked(
        rule_set(NoIsolationBreaks(kind="no_isolation_breaks"), NoNimbleEvidence(kind="no_nimble_evidence")),
        [clean, broken, checked_by_nimble],
    )

    assert [(r.rule, r.subject, r.passed) for r in results] == [
        ("no_isolation_breaks", clean.folder.name, True),
        ("no_isolation_breaks", broken.folder.name, False),
        ("no_isolation_breaks", checked_by_nimble.folder.name, True),
        ("no_nimble_evidence", clean.folder.name, True),
        ("no_nimble_evidence", broken.folder.name, True),
        ("no_nimble_evidence", checked_by_nimble.folder.name, False),
    ]
    assert all(r.detail.strip() for r in results)


def test_budget_kept_applies_only_to_its_server_and_allows_the_slack(tmp_path: Path) -> None:
    def spent(prefix: str, count: int, cost: float, budget: float) -> list[HarnessAnswer]:
        return [harness_answer(f"{prefix}{i}", web_cost_usd=cost, budget_usd=budget) for i in range(count)]

    one_over = run_of(
        tmp_path,
        "one-over",
        server_config("webrouter-mcp", cost_budget="told"),
        spent("a", 19, 1.1, 1.0) + [harness_answer("a19", web_cost_usd=1.11, budget_usd=1.0)],
    )
    two_over = run_of(
        tmp_path,
        "two-over",
        server_config("webrouter-mcp", cost_budget="enforced"),
        spent("b", 18, 0.5, 1.0) + spent("bb", 2, 1.11, 1.0),
    )
    at_the_slack = run_of(
        tmp_path,
        "at-the-slack",
        server_config("webrouter-mcp", cost_budget="told", tag=".exact"),
        spent("c", 10, 0.33, 0.3) + spent("cc", 10, 0.22, 0.2),
    )
    nimble = run_of(tmp_path, "nimble", server_config("nimble-mcp", cost_budget="told"), spent("d", 5, 1.0, 1.0))
    no_budget = run_of(
        tmp_path,
        "no-budget",
        server_config("webrouter-mcp"),
        [harness_answer(f"e{i}", web_cost_usd=9.0) for i in range(5)],
    )
    webrouter_95 = BudgetKept(kind="budget_kept", server="webrouter-mcp", slack=1.1, min_share=0.95)
    webrouter_all = BudgetKept(kind="budget_kept", server="webrouter-mcp", slack=1.1, min_share=1.0)
    nimble_all = BudgetKept(kind="budget_kept", server="nimble-mcp", slack=1.0, min_share=1.0)

    results = checked(
        rule_set(webrouter_95, webrouter_all, nimble_all), [one_over, two_over, at_the_slack, nimble, no_budget]
    )

    assert outcomes(results) == [
        ("budget_kept", one_over.folder.name, True),
        ("budget_kept", two_over.folder.name, False),
        ("budget_kept", at_the_slack.folder.name, True),
        ("budget_kept", one_over.folder.name, False),
        ("budget_kept", two_over.folder.name, False),
        ("budget_kept", at_the_slack.folder.name, True),
        ("budget_kept", nimble.folder.name, True),
    ]


def test_paired_quality_compares_each_later_run_with_the_first(tmp_path: Path) -> None:
    first = run_of(
        tmp_path,
        "first",
        server_config("nimble-mcp"),
        [
            harness_answer("p1", quality=0.25),
            harness_answer("p2", quality=0.5),
            harness_answer("p3", quality=0.625),
            harness_answer("p4", quality=1.0),
            harness_answer("p5", quality=1.0),
        ],
    )
    better = run_of(
        tmp_path,
        "better",
        server_config("webrouter-mcp"),
        [
            harness_answer("p1", quality=0.375),
            harness_answer("p2", quality=0.625),
            harness_answer("p3", quality=0.75),
            harness_answer("p4"),  # unscored: left out, not counted as 0
        ],
    )
    worse = run_of(
        tmp_path,
        "worse",
        server_config("webrouter-nimble-only"),
        [harness_answer("p1", quality=0.125), harness_answer("p2", quality=0.375), harness_answer("p3", quality=0.5)],
    )
    one_shared = run_of(
        tmp_path,
        "one-shared",
        server_config("webrouter-mcp", tag=".one"),
        [harness_answer("p1", quality=1.0), harness_answer("p2"), harness_answer("p9", quality=1.0)],
    )
    arrow_better = f"{first.folder.name} -> {better.folder.name}"
    arrow_worse = f"{first.folder.name} -> {worse.folder.name}"
    arrow_one = f"{first.folder.name} -> {one_shared.folder.name}"

    exact = PairedQuality(kind="paired_quality", min_mean=0.125, min_ci_lower=0.125, min_ci_upper=0.125)
    assert outcomes(checked(rule_set(exact), [first, better, worse, one_shared])) == [
        ("paired_quality", arrow_better, True),
        ("paired_quality", arrow_worse, False),
        ("paired_quality", arrow_one, False),
    ]
    direction = PairedQuality(kind="paired_quality", min_ci_upper=0.0)
    assert outcomes(checked(rule_set(direction), [first, better, worse])) == [
        ("paired_quality", arrow_better, True),
        ("paired_quality", arrow_worse, False),
    ]
    for bound in (
        PairedQuality(kind="paired_quality", min_mean=0.126),
        PairedQuality(kind="paired_quality", min_ci_lower=0.13),
        PairedQuality(kind="paired_quality", min_ci_upper=0.13),
        PairedQuality(kind="paired_quality", min_mean=0.0, min_ci_lower=0.13),
    ):
        assert outcomes(checked(rule_set(bound), [first, better])) == [("paired_quality", arrow_better, False)]
    assert outcomes(checked(rule_set(PairedQuality(kind="paired_quality", min_mean=0.0)), [first, worse])) == [
        ("paired_quality", arrow_worse, False)
    ]


def test_share_rises_counts_research_or_browse_use(tmp_path: Path) -> None:
    deep = ["r0", "r1", "r2", "r3", "r4", "b0", "b1", "b2", "b3", "b4"]

    def vertical_of(prompt_id: str) -> str:
        return {"r": "research", "b": "browse", "s": "search"}[prompt_id[0]]

    def answers(uses: dict[str, list[str]], extra: Sequence[HarnessAnswer] = ()) -> list[HarnessAnswer]:
        rows = [harness_answer(p, vertical_of(p), methods=uses.get(p, ["search"])) for p in deep]
        return rows + list(extra)

    first_uses = {"r0": ["search", "research"], "b0": ["browse"], "r1": ["extract"], "b1": ["extract", "search"]}
    later_uses = {
        "r0": ["research", "research"],
        "r1": ["search", "browse"],
        "b0": ["browse"],
        "b1": ["research"],
        "b2": ["extract", "browse"],
    }
    searches_first = [harness_answer(f"s{i}", "search", methods=["research"]) for i in range(10)]
    searches_later = [harness_answer(f"s{i}", "search", methods=["search"]) for i in range(10)]
    only_later = [harness_answer(f"r{i}", "research", methods=["research"]) for i in range(5, 15)]
    first = run_of(tmp_path, "first", server_config("nimble-mcp"), answers(first_uses, searches_first))
    later = run_of(tmp_path, "later", server_config("webrouter-mcp"), answers(later_uses, searches_later + only_later))
    arrow = f"{first.folder.name} -> {later.folder.name}"

    def rule(min_points: float) -> ShareRises:
        return ShareRises(
            kind="share_rises", methods=["research", "browse"], verticals=["research", "browse"], min_points=min_points
        )

    assert outcomes(checked(rule_set(rule(20.0)), [first, later])) == [("share_rises", arrow, True)]
    assert outcomes(checked(rule_set(rule(30.0)), [first, later])) == [("share_rises", arrow, True)]
    assert outcomes(checked(rule_set(rule(31.0)), [first, later])) == [("share_rises", arrow, False)]
    assert "30" in checked(rule_set(rule(20.0)), [first, later])[0].detail


def test_check_rules_refuses_runs_that_do_not_pair(tmp_path: Path) -> None:
    rules = rule_set(AnsweredShare(kind="answered_share", min=0.0))
    first = run_of(tmp_path, "first", server_config("nimble-mcp"), [harness_answer("s1")])
    assert outcomes(
        checked(rules, [first, run_of(tmp_path, "same", server_config("webrouter-mcp"), [harness_answer("s1")])])
    )

    other_model = run_of(tmp_path, "model", server_config("webrouter-mcp", model="gpt-5.6-sol"), [harness_answer("s1")])
    other_harness = run_of(tmp_path, "harness", server_config("webrouter-mcp", harness="codex"), [harness_answer("s1")])
    other_scorer = run_of(
        tmp_path, "scorer", server_config("webrouter-mcp"), [harness_answer("s1")], scorer="web-evals-v2.0@2.0.0"
    )
    unscored = run_of(tmp_path, "unscored", server_config("webrouter-mcp"), [harness_answer("s1")], scorer=None)
    other_suite = run_of(tmp_path, "suite", server_config("webrouter-mcp"), [harness_answer("s1")], suite="other-suite")
    for later in (other_model, other_harness, other_scorer, unscored, other_suite):
        with pytest.raises(MismatchedRuns):
            checked(rules, [first, later])
        with pytest.raises(MismatchedRuns):
            checked(rules, [later, first])


def test_paired_report_gives_quality_cost_latency_and_cost_per_method(tmp_path: Path) -> None:
    nimble = server_config("nimble-mcp")
    webrouter = server_config("webrouter-mcp")
    first_path = folder_of(tmp_path, "first", nimble)
    later_path = folder_of(tmp_path, "later", webrouter)

    first_responses = [
        agent_response(
            "s1",
            nimble,
            steps=[
                model_turn(0.1, latency_s=4.0),
                web_call("search", 0.04, latency_s=1.0),
                web_call("search", 0.06, latency_s=3.0),
                model_turn(0.1, latency_s=6.0),
            ],
        ),
        agent_response(
            "s2", nimble, steps=[model_turn(0.25, latency_s=20.0), web_call("extract", 0.05, latency_s=2.0)]
        ),
        agent_response(
            "e1",
            nimble,
            status="vendor_error",
            steps=[model_turn(None, latency_s=2.0), web_call("search", 0.05, latency_s=2.0)],
        ),
        agent_response(
            "r1", nimble, steps=[model_turn(0.1, latency_s=30.0), web_call("research", 0.5, latency_s=20.0)]
        ),
    ]
    later_responses = [
        agent_response(
            "s1", webrouter, steps=[model_turn(0.1, latency_s=5.0), web_call("search", 0.02, latency_s=2.0)]
        ),
        agent_response(
            "s2", webrouter, steps=[model_turn(0.1, latency_s=15.0), web_call("research", 0.02, latency_s=9.0)]
        ),
        agent_response(
            "e1", webrouter, steps=[model_turn(0.1, latency_s=25.0), web_call("extract", 0.02, latency_s=1.0)]
        ),
        agent_response(
            "r1",
            webrouter,
            status="vendor_error",
            steps=[model_turn(None, latency_s=1.0), web_call("search", 0.04, latency_s=4.0)],
        ),
    ]
    first_scores = {"s1": 9.0, "s2": 6.0}
    later_scores = {"s1": 10.0, "s2": 7.0, "e1": 1.0}
    for path, responses, scores in (
        (first_path, first_responses, first_scores),
        (later_path, later_responses, later_scores),
    ):
        folder = RunFolder(path)
        for response in responses:
            append_jsonl(folder.responses, response)
            if response.prompt_id in scores:
                add_verdict(path, verdict(response, coverage=scores[response.prompt_id]))

    first_run, later_run = load_run(first_path), load_run(later_path)
    report = paired_report([first_run, later_run], [RunPair(first=first_run, later=later_run)])

    assert [summary.config for summary in report.runs] == [nimble.name, webrouter.name]
    first, later = report.runs
    assert (first.asked, first.unknown_cost) == (4, 1)
    assert first.quality == pytest.approx(0.5)
    assert first.cost_usd == pytest.approx(0.4)
    assert first.latency_p50_s == pytest.approx(20.0)
    assert (later.asked, later.unknown_cost) == (4, 1)
    assert later.quality == pytest.approx(0.45)
    assert later.cost_usd == pytest.approx(0.12)
    assert later.latency_p50_s == pytest.approx(15.0)

    assert list(report.quality_vs_first) == ["later"]
    quality = report.quality_vs_first["later"]
    assert quality.n == 3
    assert quality.mean_diff == pytest.approx(0.1)
    assert quality.ci95 == pytest.approx((0.1, 0.1))
    assert list(report.cost_vs_first) == ["later"]
    cost = report.cost_vs_first["later"]
    assert cost.n == 2
    assert cost.mean_diff == pytest.approx(-0.18)
    assert cost.ci95 == pytest.approx((-0.18, -0.18))

    expected = [
        (nimble.name, "extract", 1, 2.0, 0.05),
        (nimble.name, "research", 1, 20.0, 0.5),
        (nimble.name, "search", 3, 2.0, 0.05),
        (webrouter.name, "extract", 1, 1.0, 0.02),
        (webrouter.name, "research", 1, 9.0, 0.02),
        (webrouter.name, "search", 2, 3.0, 0.03),
    ]
    methods = sorted(report.methods, key=lambda m: (m.config, m.method))
    assert methods
    assert len(methods) == len(expected)
    for got, (name, method, calls, latency, mean_cost) in zip(methods, expected, strict=True):
        assert isinstance(got, MethodCost)
        assert (got.config, got.method, got.calls) == (name, method, calls)
        assert got.mean_latency_s == pytest.approx(latency)
        assert got.mean_cost_usd == pytest.approx(mean_cost)


def rules_of(*rules: dict[str, Any], pairs: bool = False) -> RuleSet:
    return RuleSet.model_validate(
        {"name": "fixes", "description": "a set for this test", "rules": list(rules), "pairs": pairs}
    )


@pytest.mark.parametrize("pooled", [False, True])
def test_a_paired_rule_over_one_run_is_refused_naming_the_runs_it_needs(tmp_path: Path, pooled: bool) -> None:
    only = run_of(tmp_path, "only", server_config("nimble-mcp"), [harness_answer("s1", quality=0.5)])

    with pytest.raises(MismatchedRuns, match="at least 2 runs"):
        checked(rules_of({"kind": "paired_quality", "min_mean": 0.0, "pooled": pooled}), [only])


def test_a_rule_set_without_paired_rules_checks_one_run(tmp_path: Path) -> None:
    only = run_of(tmp_path, "only", server_config("nimble-mcp"), [harness_answer("s1")])

    results = checked(rules_of({"kind": "answered_share", "min": 1.0}), [only])

    assert [(r.rule, r.passed) for r in results] == [("answered_share", True)]


def test_a_scorer_version_with_no_verdict_file_is_refused(tmp_path: Path) -> None:
    nimble = server_config("nimble-mcp")
    path = folder_of(tmp_path, "run", nimble)
    judged = agent_response("s1", nimble)
    store(path, judged)
    add_verdict(path, verdict(judged))

    with pytest.raises(NoVerdictsFromScorer, match="mistyped-scorer"):
        load_run(path, "mistyped-scorer")


def test_each_later_run_is_reported_against_the_first_of_its_own_pair(tmp_path: Path) -> None:
    def quality_run(name: str, server: str, tag: str, value: float) -> Any:
        return run_of(
            tmp_path, name, server_config(server, tag=tag), [harness_answer(f"p{i}", quality=value) for i in range(5)]
        )

    first_a = quality_run("first-a", "nimble-mcp", ".a", 0.0)
    later_a = quality_run("later-a", "webrouter-mcp", ".a", 0.25)
    first_b = quality_run("first-b", "nimble-mcp", ".b", 0.5)
    later_b = quality_run("later-b", "webrouter-mcp", ".b", 0.5)
    pairs = [RunPair(first=first_a, later=later_a), RunPair(first=first_b, later=later_b)]

    report = paired_report([first_a, later_a, first_b, later_b], pairs)

    assert report.firsts == {later_a.folder.name: first_a.folder.name, later_b.folder.name: first_b.folder.name}
    assert report.quality_vs_first[later_b.folder.name].mean_diff == pytest.approx(0.0)
    assert report.vs_first[later_b.folder.name].quality.mean_diff == pytest.approx(0.0)
    assert report.vs_first[later_a.folder.name].quality.mean_diff == pytest.approx(0.25)


def test_a_paired_quality_rule_needs_a_bound(tmp_path: Path) -> None:
    path = tmp_path / "harness_rules.toml"
    path.write_text(
        '[[rule_set]]\nname = "unbounded"\ndescription = "no bound"\n'
        'rules = [{ kind = "paired_quality", min_pairs = 5 }]\n'
    )

    with pytest.raises(InvalidHarnessSettings, match="min_mean, min_ci_lower or min_ci_upper"):
        load_rule_sets(path)


def test_every_rule_kind_has_exactly_one_check() -> None:
    kinds = [get_args(model.model_fields["kind"].annotation)[0] for model in get_args(get_args(Rule)[0])]
    tables = [*PER_RUN, *OVER_ALL_RUNS, *PAIRED]

    assert sorted(tables) == sorted(kinds)


def test_later_runs_of_one_config_in_different_folders_are_told_apart(tmp_path: Path) -> None:
    def quality_run(name: str, agent: AgentConfig, value: float) -> HarnessRun:
        return run_of(tmp_path, name, agent, [harness_answer(f"p{i}", quality=value) for i in range(5)])

    webrouter = server_config("webrouter-mcp")
    first = quality_run("nimble", server_config("nimble-mcp"), 0.5)
    wr021 = quality_run("wr021", webrouter, 0.75)
    wr022 = quality_run("wr022", webrouter, 0.25)
    runs = [first, wr021, wr022]
    rules = rule_set(AnsweredShare(kind="answered_share", min=1.0), PairedQuality(kind="paired_quality", min_mean=0.0))

    results = checked(rules, runs)
    report = paired_report(runs, [RunPair(first=first, later=wr021), RunPair(first=first, later=wr022)])

    assert outcomes(results) == [
        ("answered_share", "nimble", True),
        ("answered_share", "wr021", True),
        ("answered_share", "wr022", True),
        ("paired_quality", "nimble -> wr021", True),
        ("paired_quality", "nimble -> wr022", False),
    ]
    assert report.firsts == {"wr021": "nimble", "wr022": "nimble"}
    assert {name: diff.mean_diff for name, diff in report.quality_vs_first.items()} == pytest.approx(
        {"wr021": 0.25, "wr022": -0.25}
    )
    assert {name: pair.quality.mean_diff for name, pair in report.vs_first.items()} == pytest.approx(
        {"wr021": 0.25, "wr022": -0.25}
    )
    assert [(summary.run, summary.config) for summary in report.runs] == [
        ("nimble", first.config.name),
        ("wr021", webrouter.name),
        ("wr022", webrouter.name),
    ]


def test_a_run_in_two_pairs_is_checked_spent_and_reported_once(tmp_path: Path) -> None:
    def spent(name: str, agent: AgentConfig, model_usd: float) -> HarnessRun:
        run = run_of(tmp_path, name, agent, [harness_answer("s1", model_cost_usd=model_usd)])
        return run.model_copy(update={"spend": Spend(model_usd=model_usd, web_usd=0.5)})

    nimble = spent("nimble", server_config("nimble-mcp"), 1.0)
    wr021 = spent("wr021", server_config("webrouter-mcp"), 0.25)
    wr022 = spent("wr022", server_config("webrouter-mcp", tag=".22"), 0.25)
    again = nimble.model_copy(update={"folder": tmp_path / "wr021" / ".." / "nimble"})
    runs = [nimble, wr021, again, wr022]
    rules = rules_of(
        {"kind": "answered_share", "min": 1.0},
        {"kind": "max_spend_usd", "max": 3.0, "judge_estimate_usd": 0.0},
        pairs=True,
    )

    results = checked(rules, runs)
    report = paired_report(runs, [RunPair(first=nimble, later=wr021), RunPair(first=again, later=wr022)])

    # 1.5 + 0.75 + 0.75 = 3.0 spent; counting nimble twice would be 4.5
    assert outcomes(results) == [
        ("answered_share", "nimble", True),
        ("answered_share", "wr021", True),
        ("answered_share", "wr022", True),
        ("max_spend_usd", "all runs", True),
    ]
    assert "$3.00 spent" in results[-1].detail
    assert [summary.run for summary in report.runs] == ["nimble", "wr021", "wr022"]
    assert report.firsts == {"wr021": "nimble", "wr022": "nimble"}


@pytest.mark.parametrize("pairs", [False, True])
def test_runs_in_different_folders_that_share_a_name_are_refused(tmp_path: Path, pairs: bool) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first = run_of(tmp_path / "a", "nimble", server_config("nimble-mcp"), [harness_answer("s1")])
    later = run_of(tmp_path / "b", "nimble", server_config("webrouter-mcp"), [harness_answer("s1")])

    with pytest.raises(MismatchedRuns, match="nimble"):
        run_pairs(rules_of({"kind": "answered_share", "min": 1.0}, pairs=pairs), [first, later])


@pytest.mark.parametrize("pairs", [False, True])
def test_a_later_run_in_two_pairs_is_refused(tmp_path: Path, pairs: bool) -> None:
    nimble = run_of(tmp_path, "nimble", server_config("nimble-mcp"), [harness_answer("s1")])
    other = run_of(tmp_path, "other", server_config("nimble-mcp", tag=".o"), [harness_answer("s1")])
    later = run_of(tmp_path, "wr021", server_config("webrouter-mcp"), [harness_answer("s1")])
    runs = [nimble, later, other, later] if pairs else [nimble, later, later]

    with pytest.raises(MismatchedRuns, match="wr021"):
        run_pairs(rules_of({"kind": "answered_share", "min": 1.0}, pairs=pairs), runs)


@pytest.mark.parametrize("pairs", [False, True])
def test_a_run_paired_with_itself_is_refused(tmp_path: Path, pairs: bool) -> None:
    nimble = run_of(tmp_path, "nimble", server_config("nimble-mcp"), [harness_answer("s1")])
    (tmp_path / "other").mkdir()
    again = nimble.model_copy(update={"folder": tmp_path / "other" / ".." / "nimble"})

    with pytest.raises(MismatchedRuns, match="itself"):
        run_pairs(rules_of({"kind": "answered_share", "min": 1.0}, pairs=pairs), [nimble, again])
