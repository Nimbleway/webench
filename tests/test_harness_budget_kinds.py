"""A run sets each kind of budget, cost or time, only when its arm has that kind or the command gives a source for
that kind alone: ``--budgets-from`` serves the kinds the arm has, never one it doesn't."""

from pathlib import Path

import pytest

from tests.harness_fakes import (
    COST_TOLD,
    NIMBLE,
    NIMBLE_TOLD,
    NO_BUDGET,
    QUESTIONS,
    ROOT,
    TIME_TOLD,
    TOLD,
    budget_file,
    harness_settings,
    make_root,
    ok_answer,
    pairs_of,
    plan_for,
    question_budgets,
    run_folder,
    stored_budgets,
)
from webench.errors import BudgetsChanged, NoReferenceAnswers
from webench.harness.arms import HarnessArm, QuestionBudget
from webench.harness.budgets import BUDGETS_FILE, BudgetSources, Typical, draw
from webench.harness.settings import load_harness_settings


def test_a_time_only_arm_draws_from_a_reference_with_no_counted_cost_answers(tmp_path: Path) -> None:
    settings = harness_settings()
    lines = [ok_answer(f"q{i}", TOLD, [seconds], [0.5]) for i, seconds in enumerate((30.0, 50.0, 70.0), 1)]
    reference = run_folder(tmp_path / "ref", [TOLD], lines)

    budgets = question_budgets(tmp_path / "run", QUESTIONS, TIME_TOLD, BudgetSources(reference=reference), settings)

    time = draw(pairs_of(QUESTIONS), 50.0, settings.budgets.time)
    assert budgets == {p.id: QuestionBudget(time_s=time[p.id]) for p in QUESTIONS}
    assert stored_budgets(tmp_path / "run").typical == Typical(cost_usd=None, time_s=50.0, answers=None)


def test_a_cost_only_arm_keeps_no_time_typical_from_its_reference(tmp_path: Path) -> None:
    settings = harness_settings()
    reference = run_folder(tmp_path / "ref", [NO_BUDGET], [ok_answer("q1", NO_BUDGET, [10.0], [0.04])])

    question_budgets(tmp_path / "run", QUESTIONS, COST_TOLD, BudgetSources(reference=reference), settings)

    stored = stored_budgets(tmp_path / "run")
    assert stored.typical == Typical(cost_usd=0.04, time_s=None, answers=1)
    assert all(budget.time_s is None for budget in stored.budgets.values())


BOTH_TOLD = HarnessArm(harness="claude-code", server="nimble-mcp", cost_budget="told", time_budget="told")


FRESH_TESTS = ("s1", "e1", "r1", "s2")  # the test split of make_root's suite


COST_BUDGETS = {"s1": 0.05, "e1": 0.08, "r1": 0.3, "s2": 0.06}


TIME_BUDGETS = {"s1": 40.0, "e1": 55.0, "r1": 300.0, "s2": 35.0}


def test_a_cost_only_arm_needs_only_a_cost_budget_file(tmp_path: Path) -> None:
    settings = load_harness_settings(ROOT / "harness_configs.toml")
    cost_file = budget_file(tmp_path / "cost.json", "typical_usd", 0.07, 1231, COST_BUDGETS)
    root = make_root(tmp_path)
    prompts = plan_for(root, NIMBLE).prompts

    budgets = question_budgets(tmp_path / "run", prompts, NIMBLE_TOLD, BudgetSources(cost_file=cost_file), settings)

    assert budgets == {p.id: QuestionBudget(cost_usd=COST_BUDGETS[p.id]) for p in prompts}
    with pytest.raises(BudgetsChanged, match="time"):
        question_budgets(tmp_path / "run", prompts, BOTH_TOLD, BudgetSources(cost_file=cost_file), settings)


def test_a_time_only_arm_needs_only_a_time_budget_file(tmp_path: Path) -> None:
    settings = load_harness_settings(ROOT / "harness_configs.toml")
    time_file = budget_file(tmp_path / "time.json", "typical_s", 50.0, 1232, TIME_BUDGETS)
    root = make_root(tmp_path)
    prompts = plan_for(root, NIMBLE).prompts

    budgets = question_budgets(tmp_path / "run", prompts, TIME_TOLD, BudgetSources(time_file=time_file), settings)

    assert budgets == {p.id: QuestionBudget(time_s=TIME_BUDGETS[p.id]) for p in prompts}


def test_a_budget_file_sets_only_its_kind_and_planning_writes_nothing(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    cost_file = budget_file(tmp_path / "cost.json", "typical_usd", 0.07, 1231, COST_BUDGETS)

    cost = plan_for(root, NIMBLE_TOLD, cost_budgets_file=cost_file)
    assert sorted(cost.budgets) == sorted(FRESH_TESTS)
    assert not (cost.folder / BUDGETS_FILE).exists()
    with pytest.raises(NoReferenceAnswers, match="--time-budgets-file"):
        plan_for(root, TIME_TOLD, cost_budgets_file=cost_file)


def test_a_plain_resume_keeps_budget_files_drawn_with_another_seed(tmp_path: Path) -> None:
    settings = load_harness_settings(ROOT / "harness_configs.toml")
    cost_file = budget_file(tmp_path / "cost.json", "typical_usd", 0.07, 7, COST_BUDGETS)
    time_file = budget_file(tmp_path / "time.json", "typical_s", 50.0, 7, TIME_BUDGETS)
    prompts = plan_for(make_root(tmp_path), NIMBLE).prompts
    first = question_budgets(
        tmp_path / "run", prompts, BOTH_TOLD, BudgetSources(cost_file=cost_file, time_file=time_file), settings
    )

    assert question_budgets(tmp_path / "run", prompts, BOTH_TOLD, BudgetSources(), settings) == first


def test_a_shorter_file_for_the_kind_the_arm_lacks_drops_no_question(tmp_path: Path) -> None:
    settings = load_harness_settings(ROOT / "harness_configs.toml")
    cost_file = budget_file(tmp_path / "cost.json", "typical_usd", 0.07, 1231, COST_BUDGETS)
    time_file = budget_file(tmp_path / "time.json", "typical_s", 50.0, 1232, {"s1": 40.0, "e1": 55.0})
    prompts = plan_for(make_root(tmp_path), NIMBLE).prompts

    question_budgets(
        tmp_path / "run", prompts, NIMBLE_TOLD, BudgetSources(cost_file=cost_file, time_file=time_file), settings
    )

    assert stored_budgets(tmp_path / "run").budgets == {
        p.id: QuestionBudget(cost_usd=COST_BUDGETS[p.id], time_s={"s1": 40.0, "e1": 55.0}.get(p.id)) for p in prompts
    }
