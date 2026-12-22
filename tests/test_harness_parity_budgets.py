"""Per-question budgets as the earlier harness set them: one draw over the suite's whole test split for every stage,
the cost typical over the answers the original counted (optionally the pilot questions only), the time typical as the
median over every final answer of the budget-told nimble config, and the original's budget files imported as is."""

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import agent_response, prompt
from tests.harness_fakes import (
    BOTH,
    COST_TOLD,
    NIMBLE_TOLD,
    NO_BUDGET,
    QUESTIONS,
    TOLD,
    FakeAgent,
    HarnessApi,
    budget_file,
    harness_agent,
    harness_command,
    harness_settings,
    make_root,
    ok_answer,
    pairs_of,
    plan_for,
    question_budgets,
    reference,
    run_folder,
    stored_budgets,
    typical_of,
)
from tests.v2_root import V2_ROOT
from webench.cli.commands import Commands
from webench.cli.settings import AgentRun
from webench.errors import BudgetsChanged
from webench.harness.arms import HarnessArm, QuestionBudget
from webench.harness.budgets import BUDGETS_FILE, BudgetsFile, BudgetSources, draw
from webench.models import AgentConfig, Response, ResponseStatus
from webench.vendors.keys import JUDGE_KEYS

ROOT = V2_ROOT
ENFORCED = harness_agent(HarnessArm(harness="claude-code", server="nimble-mcp", cost_budget="enforced"))
WEBROUTER_TOLD = harness_agent(HarnessArm(harness="claude-code", server="webrouter-mcp", cost_budget="told"))
SEARCH_ID, RESEARCH_ID, EXTRACT_ID, BROWSE_ID = (
    "v2:search:14b8b741220f",
    "v2:research:ba8b43c6285c",
    "v2:extract:17861459718d",
    "v2:browse:9795cf50458c",
)
# Values from the original's budgets_cc_sonnet.json and time_budgets_cc_sonnet.json (tests/data/harness/).
COST_BUDGETS = {SEARCH_ID: 0.076136, RESEARCH_ID: 0.052463, EXTRACT_ID: 0.096552, BROWSE_ID: 0.071487}
TIME_BUDGETS = {SEARCH_ID: 40.5, RESEARCH_ID: 26.3, EXTRACT_ID: 39.9, BROWSE_ID: 82.2}
IMPORTED = [prompt(SEARCH_ID, "search"), prompt(RESEARCH_ID, "research"), prompt(EXTRACT_ID, "extract")]


def _ended(
    prompt_id: str,
    config: AgentConfig,
    error: str | None,
    turns: Sequence[float],
    webs: Sequence[float],
    status: ResponseStatus = "vendor_error",
) -> Response:
    """A failed (or unfinished) answer with that error, model turns of those latencies and web calls of those costs."""
    steps = ok_answer(prompt_id, config, turns, webs).steps
    return agent_response(prompt_id, config, steps=steps, status=status).model_copy(update={"error": error})


def test_cost_typical_counts_ok_empty_and_isolation_answers_only(tmp_path: Path) -> None:
    excluded = [
        _ended("q5", NO_BUDGET, "server failed: nimble-mcp didn't connect", [5.0], [9.0]),
        _ended("q6", NO_BUDGET, "HTTP 500 from the proxy", [5.0], [9.0]),
        _ended("q7", NO_BUDGET, "worker crashed", [5.0], [9.0], status="our_error"),
        _ended("q8", NO_BUDGET, None, [5.0], [9.0], status="pending"),
    ]
    lines = [
        ok_answer("q1", NO_BUDGET, [10.0], [0.01, 0.01]),
        _ended("q2", NO_BUDGET, "the answer is empty", [10.0], [0.05]),
        _ended("q3", NO_BUDGET, "isolation: called WebSearch", [10.0], [0.05]),
        ok_answer("q4", NO_BUDGET, [10.0], [0.0]),
        *excluded,
        *(ok_answer(f"q{i}", TOLD, [10.0], [7.0]) for i in range(1, 9)),
        _ended("q4", NO_BUDGET, "timeout: stopped at its time limit after 1800 seconds", [1800.0], [9.0]),
    ]
    typical = typical_of(run_folder(tmp_path / "ref", [NO_BUDGET, TOLD], lines), tmp_path / "run")
    assert typical.cost_usd == pytest.approx(0.04)  # (0.02 + 0.05 + 0.05) / 3
    assert typical.answers == 3


def test_time_typical_is_the_median_over_every_final_answer_of_the_told_config(tmp_path: Path) -> None:
    lines = [
        ok_answer("q1", TOLD, [1000.0], [0.1]),  # replaced by its final answer below
        ok_answer("q1", NO_BUDGET, [999.0], [0.04]),
        _ended("q2", TOLD, "timeout: stopped at its time limit after 300 seconds", [300.0], [0.1]),
        _ended("q3", TOLD, "worker crashed", [40.0], [0.1], status="our_error"),
        ok_answer("q4", TOLD, [15.0, 10.0], [0.1]),
        *(ok_answer(f"q{i}", ENFORCED, [5000.0], [0.1]) for i in range(1, 5)),
        *(ok_answer(f"q{i}", WEBROUTER_TOLD, [7000.0], [0.1]) for i in range(1, 5)),
        ok_answer("q1", TOLD, [10.0], [0.1]),
    ]
    reference_run = run_folder(tmp_path / "ref", [NO_BUDGET, TOLD, ENFORCED, WEBROUTER_TOLD], lines)
    typical = typical_of(reference_run, tmp_path / "run")
    assert typical.time_s == pytest.approx(32.5)  # median of 10, 300, 40 and 25
    assert typical.cost_usd == pytest.approx(0.04)


def test_time_typical_falls_back_to_every_final_answer_of_the_no_budget_config(tmp_path: Path) -> None:
    lines = [
        ok_answer("q1", NO_BUDGET, [10.0], [0.04]),
        _ended("q2", NO_BUDGET, "timeout: stopped at its time limit after 600 seconds", [600.0], [9.0]),
        _ended("q3", NO_BUDGET, "server failed: nimble-mcp didn't connect", [20.0], [9.0]),
        *(ok_answer(f"q{i}", ENFORCED, [5000.0], [0.1]) for i in range(1, 4)),
        *(ok_answer(f"q{i}", WEBROUTER_TOLD, [7000.0], [0.1]) for i in range(1, 4)),
    ]
    reference_run = run_folder(tmp_path / "ref", [NO_BUDGET, ENFORCED, WEBROUTER_TOLD], lines)
    typical = typical_of(reference_run, tmp_path / "run")
    assert typical.time_s == pytest.approx(20.0)  # median of 10, 600 and 20, whatever their status
    assert typical.cost_usd == pytest.approx(0.04)  # the ok answer alone
    assert typical.answers == 1


def test_question_budgets_takes_the_time_typical_from_the_time_reference(tmp_path: Path) -> None:
    settings = harness_settings()
    cost_lines = [ok_answer("q1", NO_BUDGET, [999.0], [0.04]), ok_answer("q2", NO_BUDGET, [999.0], [0.04])]
    cost_reference = run_folder(tmp_path / "cost-ref", [NO_BUDGET], cost_lines)
    time_lines = [ok_answer(f"q{i}", TOLD, [seconds], [0.5]) for i, seconds in enumerate((30.0, 50.0, 70.0), 1)]
    time_reference = run_folder(tmp_path / "time-ref", [TOLD], time_lines)
    folder = tmp_path / "run"

    budgets = question_budgets(
        folder, QUESTIONS, BOTH, BudgetSources(reference=cost_reference, time_reference=time_reference), settings
    )

    stored = stored_budgets(folder)
    assert stored.typical.cost_usd == pytest.approx(0.04)
    assert stored.typical.time_s == pytest.approx(50.0)
    cost = draw(pairs_of(QUESTIONS), 0.04, settings.budgets.cost)
    time = draw(pairs_of(QUESTIONS), 50.0, settings.budgets.time)
    assert budgets == {p.id: QuestionBudget(cost_usd=cost[p.id], time_s=time[p.id]) for p in QUESTIONS}


def test_reference_ids_limit_the_cost_typical_but_not_the_time_typical(tmp_path: Path) -> None:
    settings = harness_settings()
    lines = [
        ok_answer("A", NO_BUDGET, [10.0], [0.01]),
        ok_answer("B", NO_BUDGET, [20.0], [0.03]),
        ok_answer("C", NO_BUDGET, [60.0], [0.20]),
    ]
    reference_run = run_folder(tmp_path / "ref", [NO_BUDGET], lines)
    folder = tmp_path / "run"

    budgets = question_budgets(
        folder, QUESTIONS, BOTH, BudgetSources(reference=reference_run, reference_ids=["A", "B"]), settings
    )

    stored = stored_budgets(folder)
    assert stored.typical.cost_usd == pytest.approx(0.02)  # (0.01 + 0.03) / 2; C's 0.20 left out
    assert stored.typical.time_s == pytest.approx(20.0)  # median of 10, 20 and 60
    cost = draw(pairs_of(QUESTIONS), 0.02, settings.budgets.cost)
    time = draw(pairs_of(QUESTIONS), 20.0, settings.budgets.time)
    assert budgets == {p.id: QuestionBudget(cost_usd=cost[p.id], time_s=time[p.id]) for p in QUESTIONS}


def test_a_resume_with_other_reference_ids_is_refused(tmp_path: Path) -> None:
    settings = harness_settings()
    lines = [ok_answer("A", NO_BUDGET, [10.0], [0.01]), ok_answer("B", NO_BUDGET, [20.0], [0.03])]
    reference_run = run_folder(tmp_path / "ref", [NO_BUDGET], lines)
    folder = tmp_path / "run"
    first = question_budgets(
        folder, QUESTIONS, BOTH, BudgetSources(reference=reference_run, reference_ids=("A",)), settings
    )

    resumed = question_budgets(
        folder, QUESTIONS, BOTH, BudgetSources(reference=reference_run, reference_ids=("A",)), settings
    )
    with pytest.raises(BudgetsChanged, match="A, B"):
        question_budgets(
            folder, QUESTIONS, BOTH, BudgetSources(reference=reference_run, reference_ids=("A", "B")), settings
        )

    assert resumed == first
    assert stored_budgets(folder).reference_ids == ("A",)


def test_one_draw_over_the_whole_split_serves_every_stage(tmp_path: Path) -> None:
    settings = harness_settings()
    reference_run = run_folder(tmp_path / "ref", [NO_BUDGET], [ok_answer("q1", NO_BUDGET, [20.0], [0.04])])
    pilot = QUESTIONS[:2]
    cost = draw(pairs_of(QUESTIONS), 0.04, settings.budgets.cost)
    time = draw(pairs_of(QUESTIONS), 20.0, settings.budgets.time)
    whole = {p.id: QuestionBudget(cost_usd=cost[p.id], time_s=time[p.id]) for p in QUESTIONS}

    pilot_budgets = question_budgets(
        tmp_path / "pilot", pilot, BOTH, BudgetSources(reference=reference_run), settings, draw_over=QUESTIONS
    )
    assert pilot_budgets == {"p1": whole["p1"], "p2": whole["p2"]}
    assert sorted(stored_budgets(tmp_path / "pilot").budgets) == ["p1", "p2", "p3", "p4", "p5"]
    # Drawn over the pilot alone, each question would be its tool's only one and get the typical value.
    small_cost = draw(pairs_of(pilot), 0.04, settings.budgets.cost)
    assert [pilot_budgets[p.id].cost_usd for p in pilot] != [small_cost[p.id] for p in pilot]

    full = question_budgets(
        tmp_path / "full", QUESTIONS, BOTH, BudgetSources(reference=reference_run), settings, draw_over=QUESTIONS
    )
    assert full == whole
    assert {p.id: full[p.id] for p in pilot} == pilot_budgets

    # A resume of the pilot folder with every question reads them back instead of refusing.
    resumed = question_budgets(tmp_path / "pilot", QUESTIONS, BOTH, BudgetSources(), settings, draw_over=QUESTIONS)
    assert resumed == whole


def test_imported_budget_files_are_used_as_they_are(tmp_path: Path) -> None:
    settings = harness_settings()
    cost_file = budget_file(tmp_path / "budgets_cc_sonnet.json", "typical_usd", 0.059175, 1231, COST_BUDGETS)
    time_file = budget_file(tmp_path / "time_budgets_cc_sonnet.json", "typical_s", 25.43, 1232, TIME_BUDGETS)
    folder = tmp_path / "run"
    files = BudgetSources(cost_file=cost_file, time_file=time_file)

    budgets = question_budgets(folder, IMPORTED, BOTH, files, settings)

    expected = {
        SEARCH_ID: QuestionBudget(cost_usd=0.076136, time_s=40.5),
        RESEARCH_ID: QuestionBudget(cost_usd=0.052463, time_s=26.3),
        EXTRACT_ID: QuestionBudget(cost_usd=0.096552, time_s=39.9),
    }
    assert budgets == expected
    stored = BudgetsFile.model_validate_json((folder / BUDGETS_FILE).read_text())
    assert str(cost_file.resolve()) in stored.source
    assert str(time_file.resolve()) in stored.source
    assert question_budgets(folder, IMPORTED, BOTH, files, settings) == expected
    assert question_budgets(folder, IMPORTED[:1], COST_TOLD, files, settings) == {
        SEARCH_ID: QuestionBudget(cost_usd=0.076136, time_s=None)
    }

    other = budget_file(tmp_path / "budgets_cc_opus.json", "typical_usd", 0.07, 1231, COST_BUDGETS)
    with pytest.raises(BudgetsChanged):
        question_budgets(folder, IMPORTED, BOTH, BudgetSources(cost_file=other, time_file=time_file), settings)
    reference_run = run_folder(tmp_path / "ref", [NO_BUDGET], [ok_answer("q1", NO_BUDGET, [20.0], [0.04])])
    with pytest.raises(BudgetsChanged):
        question_budgets(folder, IMPORTED, BOTH, BudgetSources(reference=reference_run), settings)

    unknown = prompt("v2:search:000000000000", "search")
    with pytest.raises(BudgetsChanged, match=re.escape("v2:search:000000000000")):
        question_budgets(tmp_path / "fresh", [*IMPORTED, unknown], BOTH, files, settings)


def test_plan_harness_draws_over_the_whole_test_split_and_passes_the_budget_options(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    ref = reference(tmp_path / "ref")  # its no-budget answers: s1 (web 0.02, 10 s) and e1 (web 0.04, 30 s)

    plan = plan_for(root, NIMBLE_TOLD, budgets_from=ref, ids=["s2", "r1", "s1"], limit=2, budgets_ids=["s1"])

    assert [p.id for p in plan.prompts] == ["s1", "r1"]
    assert sorted(plan.budgets) == ["r1", "s1"]
    stored = plan.budgets_file
    assert stored is not None
    assert sorted(stored.budgets) == ["e1", "r1", "s1", "s2"]
    assert stored.typical.cost_usd == pytest.approx(0.02)  # s1's answer alone
    assert stored.typical.time_s is None  # a cost-only arm, and no time source of its own


def test_agent_command_passes_the_budget_options_to_the_plan(tmp_path: Path) -> None:
    for field_name in ("time_budgets_from", "budgets_ids", "cost_budgets_file", "time_budgets_file"):
        assert field_name in AgentRun.model_fields, field_name
        description = AgentRun.model_fields[field_name].description
        assert description and description.strip(), field_name

    time_ref, cost_file, time_file = tmp_path / "time-ref", tmp_path / "cost.json", tmp_path / "time.json"
    flags = ["--cost-budget", "told", "--time-budget", "told", "--name", "budget-options-test-4b2d", "--dry-run"]
    flags += ["--time-budgets-from", str(time_ref), "--budgets-ids", "s1,e1"]
    flags += ["--cost-budgets-file", str(cost_file), "--time-budgets-file", str(time_file)]
    command = harness_command(*flags)
    assert command.time_budgets_from == time_ref
    assert command.budgets_ids == ["s1,e1"] or command.budgets_ids == ["s1", "e1"]
    assert command.cost_budgets_file == cost_file
    assert command.time_budgets_file == time_file

    seen: list[dict[str, Any]] = []

    class Recording(HarnessApi):
        def plan_harness(self, *args: Any, **kwargs: Any) -> Any:
            seen.append(kwargs)
            return super().plan_harness(*args, **kwargs)

    env = {**{key: "set-123456789" for key in JUDGE_KEYS}, "ANTHROPIC_API_KEY": "sk-ant-123456789"}
    Commands(Recording(FakeAgent(["never asked"])), ROOT, env).agent(command)
    assert len(seen) == 1
    assert seen[0]["time_budgets_from"] == time_ref
    assert seen[0]["budgets_ids"] == ["s1", "e1"]
    assert seen[0]["cost_budgets_file"] == cost_file
    assert seen[0]["time_budgets_file"] == time_file
